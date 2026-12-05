import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage import img_as_ubyte
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import ToTensor
from tqdm import tqdm

from basicsr.models.archs.DirMamba_arch import DirMamba
from basicsr.utils.options import parse

CDD_DEGRADATIONS = (
    "low", "haze", "rain", "snow",
    "low_haze", "low_rain", "low_snow", "haze_rain", "haze_snow",
    "low_haze_rain", "low_haze_snow",
)


class CDD11TestDataset(Dataset):
    def __init__(self, root, degradation):
        root = Path(root).expanduser()
        self.degradation = degradation
        self.clear_dir = root / "clear"
        input_dir = root / degradation
        if not self.clear_dir.is_dir():
            raise FileNotFoundError(f"Missing CDD-11 clear directory: {self.clear_dir}")
        self.inputs = sorted(path for path in input_dir.glob("*.png") if path.is_file())
        if not self.inputs:
            raise FileNotFoundError(f"No CDD-11 test PNGs in {input_dir}")

        for path in self.inputs:
            target = self.clear_dir / path.name
            if not target.is_file():
                raise FileNotFoundError(f"Missing GT for {path}: {target}")
        self.to_tensor = ToTensor()

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        path = self.inputs[index]
        with Image.open(path) as image:
            degraded = self.to_tensor(image.convert("RGB"))
        with Image.open(self.clear_dir / path.name) as image:
            clean = self.to_tensor(image.convert("RGB"))
        if degraded.shape != clean.shape:
            raise ValueError(f"Mismatched input and GT sizes for {path}")
        return path.name, degraded, clean


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--opt", required=True, type=Path, help="BasicSR CDD model YAML")
    parser.add_argument("--checkpoint", required=True, type=Path, help="BasicSR .pth checkpoint")
    parser.add_argument("--data_root", type=Path,
                        default=Path("datasets/CDD/test"),
                        help="CDD-11 test directory containing clear/ and degradation folders")
    parser.add_argument("--degradation", nargs="+", choices=CDD_DEGRADATIONS,
                        default=CDD_DEGRADATIONS, help="Degradations to test (default: all 11)")
    parser.add_argument("--cuda", type=int, default=0, help="Visible CUDA device index")
    parser.add_argument("--output_path", required=True, type=Path, help="Directory for restored PNGs and metrics.jsonl")
    parser.add_argument("--no_save", action="store_true", help="Write metrics only")
    return parser.parse_args(argv)


def load_model(options, checkpoint):
    network_options = dict(options["network_g"])
    if network_options.pop("type") != "DirMamba":
        raise ValueError("Expected network_g.type to be DirMamba")

    model = DirMamba(**network_options)
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    param_key = options["path"].get("param_key", "params")
    state = checkpoint_data if param_key is None else checkpoint_data[param_key]
    consume_prefix_in_state_dict_if_present(state, "module.")
    model.load_state_dict(state, strict=True)
    return model.cuda().eval()


def score_image(restored, clean):
    psnr = peak_signal_noise_ratio(clean, restored, data_range=1)
    ssim = structural_similarity(clean, restored, channel_axis=2, gaussian_weights=False,
                                 data_range=1.0, full=False)
    return psnr, ssim


@torch.no_grad()
def evaluate(model, dataset, image_dir=None):
    device = next(model.parameters()).device
    loader = DataLoader(dataset, batch_size=1, pin_memory=device.type == "cuda")
    if image_dir is not None:
        image_dir.mkdir(parents=True, exist_ok=True)

    scores = []
    for names, degraded, clean in tqdm(loader, desc=dataset.degradation, leave=False):
        prediction = model(degraded.to(device, non_blocking=True)).cpu()
        if prediction.shape != clean.shape:
            raise ValueError(f"{dataset.degradation}/{names[0]}: prediction and GT shapes differ")

        restored = prediction[0].clamp(0, 1).permute(1, 2, 0).numpy()
        target = clean[0].permute(1, 2, 0).numpy()
        scores.append(score_image(restored, target))

        if image_dir is not None:
            Image.fromarray(img_as_ubyte(restored)).save(image_dir / names[0])

    psnr, ssim = zip(*scores)
    return dict(psnr=float(np.mean(psnr)), ssim=float(np.mean(ssim)), count=len(scores))


def run_evaluation(args):
    opt_path = args.opt.expanduser().resolve(strict=True)
    checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    datasets = [CDD11TestDataset(args.data_root, name) for name in dict.fromkeys(args.degradation)]
    options = parse(str(opt_path), is_train=False)
    model = load_model(options, checkpoint)
    output = args.output_path.expanduser()

    print(f"\nCDD-11  {checkpoint}", flush=True)
    print(f"{'Degradation':<18} {'PSNR (dB)':>10} {'SSIM':>10} {'Images':>8}", flush=True)
    results = {}
    for dataset in datasets:
        name = dataset.degradation
        image_dir = None if args.no_save else output / name
        score = evaluate(model, dataset, image_dir)
        results[name] = score
        print(f"{name:<18} {score['psnr']:10.4f} {score['ssim']:10.6f} {score['count']:8d}",
              flush=True)

    average = {
        "psnr": float(np.mean([score["psnr"] for score in results.values()])),
        "ssim": float(np.mean([score["ssim"] for score in results.values()])),
        "count": sum(score["count"] for score in results.values()),
    }
    print(f"{'Average':<18} {average['psnr']:10.4f} {average['ssim']:10.6f} {average['count']:8d}",
          flush=True)

    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "metrics.jsonl"
    record = {"checkpoint": str(checkpoint), "model_config": str(opt_path),
              "data_root": str(args.data_root.expanduser().resolve()), "results": results,
              "average": average}
    with metrics_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
    print(f"Metrics saved to {metrics_path}")
    if not args.no_save:
        print(f"Restored images saved under {output}")


def main(argv=None):
    args = parse_args(argv)
    if not 0 <= args.cuda < torch.cuda.device_count():
        raise ValueError(f"CUDA device {args.cuda} is not available")
    torch.cuda.set_device(args.cuda)
    run_evaluation(args)


if __name__ == "__main__":
    main()