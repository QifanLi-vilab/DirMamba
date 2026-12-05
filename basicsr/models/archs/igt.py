import ctypes as ct
import ctypes.util
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

def _greedy_reference(graph, nh, nw):
    neighbors, scores = graph["neighbors"], graph["scores"]
    count = nh * nw
    if nh < 1 or nw < 1 or neighbors.shape != (count, 8):
        raise ValueError("neighbors must have shape [nh*nw,8].")
    if scores.ndim != 3 or scores.shape[1:] != (count, 8):
        raise ValueError("scores must have shape [B,nh*nw,8].")
    snake = [y * nw + x for y in range(nh)
             for x in (range(nw) if y % 2 == 0 else range(nw - 1, -1, -1))]
    batch = scores.shape[0]
    order = np.empty((batch, count), dtype=np.int64)
    inverse = np.empty_like(order)
    segment_start = np.zeros((batch, count), dtype=np.bool_)
    for b in range(batch):
        visited = [False] * count
        current, cursor = 0, 0
        for step in range(count):
            order[b, step] = current
            inverse[b, current] = step
            visited[current] = True
            if step == 0:
                segment_start[b, step] = True
            if step + 1 == count:
                break
            best, best_score = -1, -math.inf
            for slot in range(8):
                target = int(neighbors[current, slot])
                if target >= 0 and not visited[target]:
                    value = float(scores[b, current, slot])
                    if value > best_score:
                        best, best_score = target, value
            # Restart at the next unvisited window in serpentine order.
            if best < 0:
                while visited[snake[cursor]]:
                    cursor += 1
                best = snake[cursor]
                segment_start[b, step + 1] = True
            current = best
    return order, inverse, segment_start


def _build_neighbor_graph(descriptors, orientation, entry, exit, nh, nw,
                          patch_size, content_weight=1.0, alignment_weight=1.0,
                          continuity_weight=0.5, endpoint_weight=0.25,
                          use_cuda_kernel=True):
    batch, count, _ = descriptors.shape
    if descriptors.is_cuda and use_cuda_kernel:
        # The baseline disables confidence weighting: ci=cj=1 for every edge.
        return _cuda_backend().build_graph_cuda(
            descriptors, orientation, torch.ones_like(descriptors[..., 0]),
            entry, exit, nh, nw, patch_size, content_weight, alignment_weight,
            continuity_weight, endpoint_weight, 1.0,
        )
    device = descriptors.device
    z = F.normalize(descriptors.float(), dim=-1, eps=1e-8)
    offsets = torch.tensor(((-1, -1), (-1, 0), (-1, 1), (0, -1),
                            (0, 1), (1, -1), (1, 0), (1, 1)), device=device)
    ids = torch.arange(count, device=device)
    y = ids[:, None] // nw + offsets[None, :, 0]
    x = ids[:, None] % nw + offsets[None, :, 1]
    valid = (y >= 0) & (y < nh) & (x >= 0) & (x < nw)
    neighbors = torch.where(valid, y * nw + x, -1).contiguous()
    target = neighbors.clamp_min(0)
    dy, dx = offsets[:, 0].float(), offsets[:, 1].float()
    norm2 = dy.square() + dx.square()
    displacement = torch.stack(((dx.square() - dy.square()) / norm2,
                                2 * dx * dy / norm2), -1)
    ti = orientation[:, :, None, :]
    tj = orientation[:, target, :]
    content = (z[:, :, None, :] * z[:, target, :]).sum(-1)
    alignment = ((1 + (ti * displacement).sum(-1))
                 + (1 + (tj * displacement).sum(-1))) * 0.5
    continuity = (ti * tj).sum(-1)
    distance = torch.linalg.vector_norm(
        exit.float()[:, :, None, :] - entry.float()[:, target, :], dim=-1,
    ) / patch_size
    # Combine structure similarity, direction alignment, continuity, and an endpoint penalty.
    scores = (content_weight * content + alignment_weight * alignment
              + continuity_weight * continuity - endpoint_weight * distance)
    scores = scores.masked_fill(~valid[None], -torch.inf).contiguous()
    return {"neighbors": neighbors, "scores": scores}



_SOURCE = r'''
extern "C" __global__ void score_edges(
    const float* z, const float* orientation, const float* confidence,
    const float* entry, const float* exit, long long* neighbors, float* scores,
    int total, int n, int nw, int nh, int d, float ps,
    float wc, float wa, float wr, float we, float temperature) {
  int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= total) return;
  int slot = id % 8, i = (id / 8) % n, b = (id / 8) / n;
  int dx = 0, dy = 0;
  // Raster order of eight neighbors.
  if (slot < 3) {dy = -1; dx = slot - 1;}
  else if (slot < 5) {dy = 0; dx = slot == 3 ? -1 : 1;}
  else {dy = 1; dx = slot - 6;}
  int y = i / nw + dy, x = i % nw + dx;
  bool valid = y >= 0 && y < nh && x >= 0 && x < nw;
  int j = y * nw + x;
  if (b == 0) neighbors[(long long)i * 8 + slot] = valid ? j : -1;
  if (!valid) {scores[id] = -__int_as_float(0x7f800000); return;}
  long long a = (long long)b * n + i, c = (long long)b * n + j;
  float dot = 0, norm_i = 0, norm_j = 0;
  for (int k = 0; k < d; ++k) {
    float zi = z[a * d + k], zj = z[c * d + k];
    dot += zi * zj; norm_i += zi * zi; norm_j += zj * zj;
  }
  float content = dot / (fmaxf(sqrtf(norm_i), 1e-8f) * fmaxf(sqrtf(norm_j), 1e-8f));
  float ci = fminf(fmaxf(confidence[a], 0.f), 1.f);
  float cj = fminf(fmaxf(confidence[c], 0.f), 1.f);
  float ti0 = orientation[a * 2], ti1 = orientation[a * 2 + 1];
  float tj0 = orientation[c * 2], tj1 = orientation[c * 2 + 1];
  float length2 = dx * dx + dy * dy;
  float v0 = (dx * dx - dy * dy) / length2, v1 = (2.f * dx * dy) / length2;
  float align = .5f * (ci * (1.f + ti0 * v0 + ti1 * v1)
                       + cj * (1.f + tj0 * v0 + tj1 * v1));
  float continuity = ci * cj * (ti0 * tj0 + ti1 * tj1);
  float ey = exit[a * 2] - entry[c * 2], ex = exit[a * 2 + 1] - entry[c * 2 + 1];
  float distance = sqrtf(ey * ey + ex * ex) / ps;
  scores[id] = (wc * content + wa * align + wr * continuity - we * distance) / temperature;
}

extern "C" __global__ void greedy_path(
    const long long* neighbors, const float* scores, unsigned char* visited,
    long long* order, long long* inverse, unsigned char* starts, int n, int nw) {
  const int b = blockIdx.x, lane = threadIdx.x;
  const long long base = (long long)b * n;
  const float negative_inf = -__int_as_float(0x7f800000);
  extern __shared__ unsigned char local_seen[];
  unsigned char* seen = n <= 32768 ? local_seen : visited + base;
  for (int i = lane; i < n; i += 32) seen[i] = 0;
  __syncwarp();
  int current = 0, cursor = 0, start_flag = 1;
  for (int step = 0; step < n; ++step) {
    if (lane == 0) {
      seen[current] = 1;
      order[base + step] = current;
      inverse[base + current] = step;
      starts[base + step] = start_flag;
      start_flag = 0;
    }
    __syncwarp();
    if (step + 1 == n) break;
    float value = negative_inf;
    int slot = 2147483647;
    if (lane < 8) {
      int target = (int)neighbors[(long long)current * 8 + lane];
      if (target >= 0 && !seen[target]) {
        float candidate_value = scores[(base + current) * 8 + lane];
        // Exclude NaN and -inf, as in the reference comparison.
        if (candidate_value > negative_inf) {
          value = candidate_value;
          slot = lane;
        }
      }
    }
    for (int delta = 16; delta > 0; delta /= 2) {
      float other_value = __shfl_down_sync(0xffffffff, value, delta);
      int other_slot = __shfl_down_sync(0xffffffff, slot, delta);
      if (other_value > value || (other_value == value && other_slot < slot)) {
        value = other_value;
        slot = other_slot;
      }
    }
    if (lane == 0) {
      if (slot != 2147483647) {
        current = (int)neighbors[(long long)current * 8 + slot];
      } else {
        int candidate = 0;
        while (cursor < n) {
          int row = cursor / nw, col = cursor % nw;
          candidate = row * nw + ((row & 1) ? nw - 1 - col : col);
          if (!seen[candidate]) break;
          ++cursor;
        }
        current = candidate;
        start_flag = 1;
      }
    }
    current = __shfl_sync(0xffffffff, current, 0);
  }
}
'''



def _library(kind):
    if kind == "cuda":
        return ct.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    libdir = Path(torch.__file__).resolve().parent / "lib"
    patterns = ("nvrtc64_*.dll",) if sys.platform == "win32" else ("libnvrtc.so*",)
    candidates = [str(p) for pattern in patterns for p in libdir.glob(pattern)]
    # Linux wheels can package NVRTC in nvidia/cuda_nvrtc/lib instead of torch/lib.
    for root in sys.path:
        cuda_lib = Path(root) / "nvidia" / "cuda_nvrtc" / "lib"
        if cuda_lib.is_dir():
            candidates.extend(str(p) for p in cuda_lib.glob("libnvrtc.so*"))
    located = ctypes.util.find_library("nvrtc")
    if located:
        candidates.append(located)
    for candidate in candidates:
        # Avoid similarly named builtins and alternate variants.
        if "builtins" in candidate or "alt" in Path(candidate).name:
            continue
        try:
            return ct.CDLL(candidate)
        except OSError:
            continue
    raise RuntimeError(
        "NVRTC library not found. Install the CUDA runtime matching PyTorch "
        "(including NVRTC), or explicitly use scan_backend='cpu_reference'."
    )


class _CudaGreedyScan:
    def __init__(self):
        self.driver = _library("cuda")
        self.nvrtc = _library("nvrtc")
        self.kernels = {}
        signatures = {
            "nvrtcCreateProgram": [ct.POINTER(ct.c_void_p), ct.c_char_p, ct.c_char_p,
                                   ct.c_int, ct.c_void_p, ct.c_void_p],
            "nvrtcCompileProgram": [ct.c_void_p, ct.c_int, ct.POINTER(ct.c_char_p)],
            "nvrtcGetProgramLogSize": [ct.c_void_p, ct.POINTER(ct.c_size_t)],
            "nvrtcGetProgramLog": [ct.c_void_p, ct.c_void_p],
            "nvrtcGetPTXSize": [ct.c_void_p, ct.POINTER(ct.c_size_t)],
            "nvrtcGetPTX": [ct.c_void_p, ct.c_void_p],
            "nvrtcDestroyProgram": [ct.POINTER(ct.c_void_p)],
        }
        for name, arguments in signatures.items():
            fn = getattr(self.nvrtc, name)
            fn.argtypes, fn.restype = arguments, ct.c_int
        signatures = {
            "cuCtxGetCurrent": [ct.POINTER(ct.c_void_p)],
            "cuModuleLoadData": [ct.POINTER(ct.c_void_p), ct.c_void_p],
            "cuModuleGetFunction": [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_char_p],
            "cuLaunchKernel": [ct.c_void_p, ct.c_uint, ct.c_uint, ct.c_uint,
                               ct.c_uint, ct.c_uint, ct.c_uint, ct.c_uint,
                               ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_void_p],
        }
        for name, arguments in signatures.items():
            fn = getattr(self.driver, name)
            fn.argtypes, fn.restype = arguments, ct.c_int

    @staticmethod
    def _check(status, operation):
        if status:
            raise RuntimeError(f"{operation} failed with CUDA/NVRTC status {status}.")

    def _kernel(self, device):
        context = ct.c_void_p()
        self._check(self.driver.cuCtxGetCurrent(ct.byref(context)), "cuCtxGetCurrent")
        key = (device.index, context.value)
        if key in self.kernels:
            return self.kernels[key][1]
        major, minor = torch.cuda.get_device_capability(device)
        options = (ct.c_char_p * 2)(
            f"--gpu-architecture=compute_{major}{minor}".encode(), b"--std=c++14")
        program = ct.c_void_p()
        self._check(self.nvrtc.nvrtcCreateProgram(
            ct.byref(program), _SOURCE.encode(), b"greedy_path.cu", 0, None, None
        ), "nvrtcCreateProgram")
        try:
            status = self.nvrtc.nvrtcCompileProgram(program, len(options), options)
            if status:
                size = ct.c_size_t()
                self.nvrtc.nvrtcGetProgramLogSize(program, ct.byref(size))
                log = ct.create_string_buffer(max(size.value, 1))
                self.nvrtc.nvrtcGetProgramLog(program, log)
                raise RuntimeError(f"NVRTC compilation failed: {log.value.decode(errors='replace')}")
            size = ct.c_size_t()
            self._check(self.nvrtc.nvrtcGetPTXSize(program, ct.byref(size)), "nvrtcGetPTXSize")
            ptx = ct.create_string_buffer(size.value)
            self._check(self.nvrtc.nvrtcGetPTX(program, ptx), "nvrtcGetPTX")
            module = ct.c_void_p()
            self._check(self.driver.cuModuleLoadData(ct.byref(module), ptx), "cuModuleLoadData")
            functions = {}
            for name in ("greedy_path", "score_edges"):
                function = ct.c_void_p()
                self._check(self.driver.cuModuleGetFunction(
                    ct.byref(function), module, name.encode()), "cuModuleGetFunction")
                functions[name] = function
            # Keep modules alive: asynchronous launches can outlive this function.
            self.kernels[key] = (module, functions)
            return functions
        finally:
            self.nvrtc.nvrtcDestroyProgram(ct.byref(program))

    def greedy_path_cuda(self, neighbors, scores, nw):
        if not scores.is_cuda or neighbors.device != scores.device:
            raise ValueError("CUDA graph tensors on the same device are required.")
        if scores.dtype != torch.float32 or neighbors.dtype != torch.int64:
            raise ValueError("scores must be float32; neighbors must be int64.")
        if not scores.is_contiguous() or not neighbors.is_contiguous():
            raise ValueError("Contiguous graph tensors are required.")
        if scores.ndim != 3 or scores.shape[2] != 8:
            raise ValueError("scores must have shape [B,N,8].")
        batch, count, _ = scores.shape
        if count < 1 or count > 2147483647 or nw < 1 or count % nw:
            raise ValueError("Invalid grid dimensions.")
        if neighbors.shape != (count, 8):
            raise ValueError("neighbors must have shape [N,8].")
        with torch.cuda.device(scores.device):
            function = self._kernel(scores.device)["greedy_path"]
            order = torch.empty((batch, count), device=scores.device, dtype=torch.long)
            inverse = torch.empty_like(order)
            starts = torch.empty_like(order, dtype=torch.bool)
            visited = torch.empty_like(order, dtype=torch.uint8)
            if batch:
                stream = torch.cuda.current_stream(scores.device)
                # Record input allocations for lifetime safety on custom streams.
                neighbors.record_stream(stream)
                scores.record_stream(stream)
                arguments = [ct.c_void_p(t.data_ptr()) for t in
                             (neighbors, scores, visited, order, inverse, starts)]
                arguments += [ct.c_int(count), ct.c_int(nw)]
                pointers = (ct.c_void_p * len(arguments))(
                    *(ct.cast(ct.byref(arg), ct.c_void_p) for arg in arguments))
                self._check(self.driver.cuLaunchKernel(
                    function, batch, 1, 1, 32, 1, 1, count if count <= 32768 else 0,
                    ct.c_void_p(stream.cuda_stream), pointers, None), "cuLaunchKernel")
            return order, inverse, starts

    def build_graph_cuda(self, z, orientation, confidence, entry, exit, nh, nw, ps,
                         content_weight, alignment_weight, continuity_weight,
                         endpoint_weight, temperature):
        inputs = tuple(t.float().contiguous() for t in (z, orientation, confidence, entry, exit))
        if not all(t.is_cuda and t.device == z.device for t in inputs):
            raise ValueError("All graph inputs must be on the same CUDA device.")
        batch, count, dim = z.shape
        total = batch * count * 8
        if total > 2147483647:
            raise ValueError("Graph too large for the CUDA edge index.")
        with torch.cuda.device(z.device):
            function = self._kernel(z.device)["score_edges"]
            neighbors = torch.empty((count, 8), dtype=torch.long, device=z.device)
            scores = torch.empty((batch, count, 8), dtype=torch.float32, device=z.device)
            # The model has B>0; reject B=0 so neighbor memory is never uninitialized.
            if batch < 1:
                raise ValueError("An empty batch cannot construct scan neighbors.")
            stream = torch.cuda.current_stream(z.device)
            for tensor in inputs:
                tensor.record_stream(stream)
            arguments = [ct.c_void_p(t.data_ptr()) for t in (*inputs, neighbors, scores)]
            arguments += [ct.c_int(v) for v in (total, count, nw, nh, dim)]
            arguments += [ct.c_float(v) for v in
                          (ps, content_weight, alignment_weight, continuity_weight,
                           endpoint_weight, temperature)]
            pointers = (ct.c_void_p * len(arguments))(
                *(ct.cast(ct.byref(arg), ct.c_void_p) for arg in arguments))
            self._check(self.driver.cuLaunchKernel(
                function, (total + 127) // 128, 1, 1, 128, 1, 1, 0,
                ct.c_void_p(stream.cuda_stream), pointers, None), "cuLaunchKernel(score_edges)")
            return {"neighbors": neighbors, "scores": scores}


_BACKEND = None


def _cuda_backend():
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = _CudaGreedyScan()
    return _BACKEND


"""Build a greedy scan over an eight-neighbor window graph."""

class GlobalWindowRouter:
    def __init__(self, patch_size=8, backend="auto", content_weight=1.0,
                 alignment_weight=1.0, continuity_weight=0.5, endpoint_weight=0.25):
        if backend not in ("auto", "cuda", "cpu_reference"):
            raise ValueError("scan_backend must be auto/cuda/cpu_reference")
        self.patch_size = patch_size
        self.backend = backend
        self.score_weights = dict(content_weight=content_weight,
                                  alignment_weight=alignment_weight,
                                  continuity_weight=continuity_weight,
                                  endpoint_weight=endpoint_weight)
        if any(not math.isfinite(v) or v < 0 for v in self.score_weights.values()):
            raise ValueError("Scan weights must be finite and nonnegative")

    @torch.no_grad()
    def __call__(self, tensor, pixel_order, nh, nw):
        jxx, jyy, jxy = tensor
        ps = self.patch_size
        descriptor = torch.stack((jxx, math.sqrt(2) * jxy, jyy), dim=-1)
        anisotropy = torch.sqrt((jxx - jyy).square() + 4 * jxy.square())
        # Rotate the gradient axis by 90 degrees to get the texture axis.
        orientation = -torch.stack((jxx - jyy, 2 * jxy), -1) / anisotropy.clamp_min(1e-20)[..., None]
        ids = torch.arange(nh * nw, device=jxx.device)
        origin = torch.stack((ids // nw, ids % nw), -1) * ps
        # Convert window scan endpoints to image coordinates.
        first, last = pixel_order[..., 0], pixel_order[..., -1]
        entry = origin[None] + torch.stack((first // ps, first % ps), -1)
        exit = origin[None] + torch.stack((last // ps, last % ps), -1)
        graph = _build_neighbor_graph(
            descriptor, orientation, entry, exit, nh, nw, ps,
            use_cuda_kernel=self.backend != "cpu_reference",
            **self.score_weights,
        )
        if jxx.is_cuda and self.backend != "cpu_reference":
            order, inverse, _ = _cuda_backend().greedy_path_cuda(
                graph["neighbors"], graph["scores"], nw,
            )
        else:
            if self.backend == "cuda":
                raise ValueError("scan_backend=cuda requires CUDA inputs")
            arrays = {key: value.detach().cpu().numpy() for key, value in graph.items()}
            order, inverse, _ = _greedy_reference(arrays, nh, nw)
            order = torch.as_tensor(order, device=jxx.device)
            inverse = torch.as_tensor(inverse, device=jxx.device)
        return order, inverse

