import argparse
import copy
import json
from itertools import groupby
from os.path import expanduser
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from net.model import build_model, read_checkpoint
from utils.dataset_utils import DenoiseTestDataset, DerainDehazeDataset
from utils.image_io import save_image_tensor
from utils.options import checkpoint_model_config, read_model_config
from utils.val_utils import AverageMeter, compute_psnr_ssim

DATASET_TASKS = {
    "3D": ("denoise_15", "denoise_25", "denoise_50", "derain", "dehaze"),
    "5D": ("denoise_25", "derain", "dehaze", "deblur", "enhance"),
}
# --dehaze_path points directly to the SOTS root containing input/ and target/.
TEST_SPLITS = {"denoise": "BSD68_jpg", "derain": "Rain100L", "gopro": "gopro", "enhance": "lol"}
BENCHMARKS = {
    "denoise_15": "BSD68 (sigma 15)",
    "denoise_25": "BSD68 (sigma 25)",
    "denoise_50": "BSD68 (sigma 50)",
    "derain": "Rain100L",
    "dehaze": "SOTS",
    "deblur": "GoPro",
    "enhance": "LOL-v1",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASET_TASKS,
                        type=str.upper, help="Evaluation preset (mode: 3D or 5D)")
    parser.add_argument("--model_config", type=Path, required=True, help="Model YAML")
    parser.add_argument("--ckpt_path", "--weights", type=Path, required=True,
                        help="Path to a trained checkpoint or state dict")
    parser.add_argument("--denoise_path", type=expanduser,
                        default="/mnt/storage/users/qfl/workspace/AIO/test/denoise")
    parser.add_argument("--derain_path", type=expanduser,
                        default="/mnt/storage/users/qfl/workspace/AIO/test/derain")
    parser.add_argument("--dehaze_path", type=expanduser,
                        default="/mnt/storage/users/qfl/workspace/AIO/test/dehaze")
    parser.add_argument("--gopro_path", type=expanduser,
                        default="/mnt/storage/users/qfl/workspace/AIO/test/deblur")
    parser.add_argument("--enhance_path", type=expanduser,
                        default="/mnt/storage/users/qfl/workspace/AIO/test/enhance")
    parser.add_argument("--cuda", type=int, default=0, help="Visible CUDA device index")
    parser.add_argument("--batch_size", type=int, default=6,
                        help="Maximum batch size for same-size images")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output_path", type=Path)
    parser.add_argument("--no_save", action="store_true", help="Skip saving noisy inputs and restored images")
    opt = parser.parse_args(argv)
    if opt.batch_size < 1:
        parser.error("--batch_size must be positive")
    if opt.cuda < 0:
        parser.error("--cuda must be non-negative")
    return opt


def load_checkpoint_model(path, yaml_path, device):
    checkpoint = read_checkpoint(path)
    saved_config = (checkpoint.get("hyper_parameters") or {}).get("model_config")
    config = (checkpoint_model_config(checkpoint, yaml_path)
              if saved_config is not None else read_model_config(yaml_path))

    state = checkpoint.get("state_dict", checkpoint.get("params", checkpoint))
    if not isinstance(state, dict) or not state or any(not isinstance(name, str) for name in state):
        raise ValueError(f"Invalid model state dict in {path}")
    for prefix in ("module.", "net."):
        if all(name.startswith(prefix) for name in state):
            state = {name.removeprefix(prefix): weight for name, weight in state.items()}

    model = build_model(config)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def build_test_dataset(opt, task):
    args = copy.copy(opt)
    if task.startswith("denoise_"):
        args.denoise_path = str(Path(args.denoise_path) / TEST_SPLITS["denoise"])
        dataset = DenoiseTestDataset(args)
        dataset.set_sigma(int(task.split("_", 1)[1]))
        return dataset

    name = "gopro" if task == "deblur" else task
    split = TEST_SPLITS.get(name)
    if split is not None:
        path_attr = f"{name}_path"
        setattr(args, path_attr, str(Path(getattr(args, path_attr)) / split))
    return DerainDehazeDataset(args, task=task, addnoise=False)


def collate_images(samples):
    batches = []
    for _, group in groupby(samples, key=lambda sample: sample[1].shape):
        names, degraded, clean = zip(*group)
        batches.append(([name[0] for name in names], torch.stack(degraded), torch.stack(clean)))
    return batches


@torch.no_grad()
def evaluate_dataset(model, device, dataset, task, output_dir=None, batch_size=1):
    if len(dataset) == 0:
        raise RuntimeError(f"No evaluation images for {task}")
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=0,
        pin_memory=device.type == "cuda", collate_fn=collate_images,
    )
    psnr, ssim = AverageMeter(), AverageMeter()
    input_dir = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        if task.startswith("denoise_"):
            input_dir = output_dir / "input"
            input_dir.mkdir(exist_ok=True)

    with tqdm(total=len(dataset), desc=task) as progress:
        for batches in loader:
            for names, degraded, clean in batches:
                restored = model(degraded.to(device, non_blocking=True)).cpu()
                image_psnr, image_ssim, count = compute_psnr_ssim(restored, clean)
                psnr.update(image_psnr, count)
                ssim.update(image_ssim, count)
                if output_dir is not None:
                    for index, name in enumerate(names):
                        filename = f"{Path(name).stem}.png"
                        save_image_tensor(restored[index:index + 1], output_dir / filename)
                        if input_dir is not None:
                            save_image_tensor(degraded[index:index + 1], input_dir / filename)
                progress.update(count)

    return dict(psnr=float(psnr.avg), ssim=float(ssim.avg), count=psnr.count)


def main(argv=None):
    opt = parse_args(argv)
    np.random.seed(opt.seed)
    torch.manual_seed(opt.seed)

    if opt.cuda >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {opt.cuda} is not available")
    device = torch.device("cuda", opt.cuda)
    torch.cuda.set_device(device)

    checkpoint = opt.ckpt_path.expanduser().resolve()
    yaml_path = opt.model_config.expanduser().resolve()
    tasks = DATASET_TASKS[opt.dataset]
    jobs = [(task, build_test_dataset(opt, task)) for task in tasks]
    model = load_checkpoint_model(checkpoint, yaml_path, device)

    output = (opt.output_path or Path("results") / checkpoint.stem).expanduser()
    
    results = {}
    for task, dataset in jobs:
        task_output = None if opt.no_save else output / task
        results[task] = evaluate_dataset(model, device, dataset, task, task_output, opt.batch_size)

    average = {
        metric: sum(results[task][metric] for task in tasks) / len(tasks)
        for metric in ("psnr", "ssim")
    }

    print(f"\nDirMamba AIO-{opt.dataset}  {checkpoint}")
    print(f"{'Benchmark':<20} {'PSNR (dB)':>10} {'SSIM':>10} {'Images':>8}")
    for task in tasks:
        score = results[task]
        label = BENCHMARKS[task]
        print(f"{label:<20} {score['psnr']:10.4f} {score['ssim']:10.6f} {score['count']:8d}")
    print(f"{'Average':<20} {average['psnr']:10.4f} {average['ssim']:10.6f}")

    metrics = {
        "checkpoint": str(checkpoint),
        "model_config": str(yaml_path),
        "dataset": opt.dataset,
        "average_tasks": tasks,
        "average": average,
        "results": results,
    }
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "metrics.jsonl"
    with metrics_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(metrics, ensure_ascii=False) + "\n")
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
