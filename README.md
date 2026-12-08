# DirMamba: Structure-Guided Directional Mamba with Uncertainty Cues for All-in-One Image Restoration

Qifan Li<sup>&#42;</sup>, Binbin Song<sup>&#42;</sup>, Yuchen Li, Yi Zheng, Kanglin Ning, Yuhuan Lu, Jiantao Zhou, Xiaopeng Fan<sup>†</sup>

<sup>&#42;</sup> Co-first author · <sup>†</sup> Corresponding author

## Installation

Use Linux with an NVIDIA GPU. Run the commands from the repository root. If you already have a CUDA-enabled PyTorch environment, install the dependencies from requirements.txt and uv in that environment.

```bash
conda create -n dirmamba python=3.10.14 pip -y
conda activate dirmamba

conda install pytorch==2.1.0 torchvision==0.16.0 pytorch-cuda=12.1 -c pytorch -c nvidia

pip install -r requirements.txt
pip install uv
```

### Mamba

Choose a Mamba release compatible with your PyTorch and CUDA setup. We recommend Mamba 2.2.2 for the reference environment above. With the CUDA toolkit (`nvcc`) available, install Mamba using the active PyTorch environment.

```bash
uv pip install wheel ninja
uv pip install --no-build-isolation "mamba-ssm==2.2.2"
```

For CDD-11, install the BasicSR package included in the repository.

```bash
python setup.py develop --no_cuda_ext
```

## Pretrained models and visual results

- [Pretrained DirMamba models](https://pan.baidu.com/s/1VrNbIXRsjLLQkpjlS8Zulw?pwd=gmut) (access code: gmut)
- [Visual results for AIO 3D, AIO 5D, and CDD-11](https://pan.baidu.com/s/1rJNfcC5e1cKCo5INM5xIhA?pwd=pu5e) (access code: pu5e)

Download the frozen prior weights from the [VIVNet repository](https://github.com/c-yn/VIVNet). Place the DirMamba and VIVNet checkpoints as shown below.

| Evaluation        | DirMamba checkpoint                      | VIVNet prior                               |
| ----------------- | ---------------------------------------- | ------------------------------------------ |
| [AIO 3D](#aio-3d) | `All_in_One/pretrained/DirMamba-3D.ckpt` | `All_in_One/pretrained/VIVNet-AIO-3D.ckpt` |
| [AIO 5D](#aio-5d) | `All_in_One/pretrained/DirMamba-5D.ckpt` | `All_in_One/pretrained/VIVNet-AIO-5D.ckpt` |
| [CDD-11](#cdd-11) | `pretrained/DirMamba-CDD.pth`            | `pretrained/VIVNet-CDD11-B.pth`            |

## AIO datasets

Download the AIO datasets using the [VIVNet dataset preparation guide](https://github.com/c-yn/VIVNet/blob/main/All_in_One/INSTALL.md#dataset-download-and-preperation). Use the directory layout and filename patterns below.

```text
AIO
├── train
│   ├── Deblur
│   │   ├── blur
│   │   │   └── GOPR0372_07_00_000047.png
│   │   │       ...
│   │   └── sharp
│   │       └── GOPR0372_07_00_000047.png
│   │           ...
│   ├── Dehaze
│   │   ├── original
│   │   │   └── 0025.jpg
│   │   │       ...
│   │   └── synthetic
│   │       ├── part1
│   │       │   └── 0025_0.8_0.1.jpg
│   │       │       ...
│   │       ├── part2
│   │       │   └── 3068_0.8_0.1.jpg
│   │       │       ...
│   │       ├── part3
│   │       │   └── 5425_0.8_0.1.jpg
│   │       │       ...
│   │       └── part4
│   │           └── 6823_0.8_0.1.jpg
│   │               ...
│   ├── Denoise
│   │   ├── 00001.bmp
│   │   └── 5096.jpg
│   │       ...
│   ├── Derain
│   │   ├── gt
│   │   │   └── norain-1.png
│   │   |       ...
│   │   └── rainy
│   │       └── rain-1.png
│   │   |       ...
│   └── Enhance
│       ├── gt
│       │   └── 2.png
│       │       ...
│       └── low
│           └── 2.png
│               ...
└── test
    ├── deblur
    │   └── gopro
    │       ├── input
    │       │   └── GOPR0384_11_00_000001.png
    │       |       ...
    │       └── target
    │           └── GOPR0384_11_00_000001.png
    │               ...
    ├── dehaze
    │   ├── input
    │   │   └── 0001_0.8_0.2.jpg
    │   |       ...
    │   └── target
    │       └── 0001.png
    │           ...
    ├── denoise
    │   ├── BSD68_jpg
    │       └── 3096.jpg
    │           ...
    ├── derain
    │   └── Rain100L
    │       ├── input
    │       │   └── rain-001.png
    │       |       ...
    │       └── target
    │           └── norain-001.png
    │               ...
    └── enhance
        └── lol
            ├── input
            │   └── 1.png
            |       ...
            └── target
                └── 1.png
                    ...
```

## Test

### AIO 3D

```bash
python All_in_One/test.py --dataset 3D \
  --model_config All_in_One/options/DirMamba-3D.yaml \
  --ckpt_path All_in_One/pretrained/DirMamba-3D.ckpt \
  --denoise_path Path/to/denoise --derain_path Path/to/derain \
  --dehaze_path Path/to/dehaze --output_path results/3D
```

### AIO 5D

```bash
python All_in_One/test.py --dataset 5D \
  --model_config All_in_One/options/DirMamba-5D.yaml \
  --ckpt_path All_in_One/pretrained/DirMamba-5D.ckpt \
  --denoise_path Path/to/denoise --derain_path Path/to/derain \
  --dehaze_path Path/to/dehaze --gopro_path Path/to/deblur \
  --enhance_path Path/to/enhance --output_path results/5D
```

```bash
e.g. Path_to_denoise -> "/mnt/storage/users/qfl/workspace/AIO/test/denoise"
```

### CDD-11

```bash
python test_cdd.py --opt CDD/CDD-B.yml \
  --checkpoint pretrained/DirMamba-CDD.pth \
  --data_root /path/to/CDD/test --output_path results/CDD-11
```

Both scripts print PSNR and SSIM and append the scores to `metrics.jsonl` in the output directory. Add `--no_save` to skip writing images.

## Acknowledgments

We thank the authors of [BasicSR](https://github.com/XPixelGroup/BasicSR) and [VIVNet](https://github.com/c-yn/VIVNet) for sharing their work.
