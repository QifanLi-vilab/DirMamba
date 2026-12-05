import argparse
import copy
import math
import re
from pathlib import Path

import yaml

PROJECT_DIR = Path(__file__).resolve().parents[1]
TASKS = ["denoise_15", "denoise_25", "denoise_50", "derain", "dehaze", "deblur", "enhance"]
TRAIN_DIRS = {"denoise": "Denoise", "derain": "Derain", "dehaze": "Dehaze",
              "gopro": "Deblur", "enhance": "Enhance"}
TEST_DIRS = {"denoise": "denoise", "derain": "derain", "dehaze": "dehaze",
             "gopro": "deblur", "enhance": "enhance"}
TEST_SPLITS = {"denoise": "BSD68_jpg", "derain": "Rain100L", "gopro": "gopro", "enhance": "lol"}


def add_data_options(parser, training=False):
    parser.add_argument("--data_root", default="/mnt/storage/users/qfl/workspace/AIO")
    for name in TEST_DIRS:
        parser.add_argument(f"--{name}_path", default=None, help="Test task root (split appended automatically)")
    if training:
        parser.add_argument("--data_file_dir", default=str(PROJECT_DIR / "data_dir"))
        for name in TRAIN_DIRS:
            parser.add_argument(f"--{name}_dir", default=None)


def resolve_data_options(opt, training=False):
    root = Path(opt.data_root).expanduser()
    for name, folder in TEST_DIRS.items():
        value = getattr(opt, f"{name}_path")
        setattr(opt, f"{name}_path", str(Path(value).expanduser() if value else root / "test" / folder))
    if training:
        for name, folder in TRAIN_DIRS.items():
            value = getattr(opt, f"{name}_dir")
            setattr(opt, f"{name}_dir", str(Path(value).expanduser() if value else root / "train" / folder))
    return opt


def train_parser():
    parser = argparse.ArgumentParser(description="DirMamba AIO training")
    add_data_options(parser, training=True)
    parser.add_argument("--model_config", required=True,
                        help="Model YAML, e.g. options/DirMamba.yaml")
    
    parser.add_argument("--de_type", nargs="+", choices=TASKS, default=TASKS.copy())
    parser.add_argument("--exp_name", default="DirMamba-3D")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=4, help="PER GPU; 4 x 8 = global batch 32")
    parser.add_argument("--num_gpus", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4, help="Workers PER GPU")
    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_epochs", type=int, default=15)
    parser.add_argument("--scheduler_epochs", type=int, default=180,
                        help="schedule is 180 even for 150 training epochs (same to prior work)")
    parser.add_argument("--eval_interval", type=int, default=5, help="Evaluate every N completed epochs; 0 disables")
    parser.add_argument("--save_interval", type=int, default=5, help="Save numbered and last checkpoints every N completed epochs")
    parser.add_argument("--log_interval", type=int, default=100, help="Write a plain-text training record every N optimizer steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ckpt_dir", default=str(PROJECT_DIR / "ckpt" / "DirMamba-3D"))
    parser.add_argument("--log_dir", default=str(PROJECT_DIR / "logs"))
    parser.add_argument("--resume", default=None, help="Resume weights, optimizer, scheduler and epoch from .ckpt")
    parser.add_argument("--eval_tile", type=int, default=0, help="0: full-image evaluation; tiling changes predictions")
    parser.add_argument("--tile_overlap", type=int, default=32)
    parser.add_argument("--fast_dev_run", action="store_true", help="Lightning one-batch training smoke test")
    return parser


def validate_train_options(opt):
    for key in ("epochs", "batch_size", "num_gpus", "patch_size", "save_interval", "log_interval"):
        if getattr(opt, key) <= 0:
            raise ValueError(f"--{key} must be positive")
    if opt.patch_size % 32:
        raise ValueError("Use --patch_size divisible by 32 (default 128)")
    if opt.num_workers < 0 or opt.eval_interval < 0:
        raise ValueError("num_workers and eval_interval must be nonnegative")
    if not 1 < opt.warmup_epochs < opt.scheduler_epochs:
        raise ValueError("Require 1 < warmup_epochs < scheduler_epochs")
    if opt.epochs > opt.scheduler_epochs:
        raise ValueError("scheduler_epochs must be at least epochs")
    if opt.lr <= 0:
        raise ValueError("lr must be positive")
    if len(opt.de_type) != len(set(opt.de_type)):
        raise ValueError("Duplicate --de_type tasks")
    return opt


OPTIONS_DIR = PROJECT_DIR / "options"


class _UniqueSafeLoader(yaml.SafeLoader):
    """Safe YAML, rejecting accidentally repeated explicit mapping keys."""
    def construct_mapping(self, node, deep=False):
        if isinstance(node, yaml.MappingNode):
            seen = set()
            for key_node, _ in node.value:
                if key_node.tag == "tag:yaml.org,2002:merge":
                    continue
                key = self.construct_object(key_node, deep=False)
                try:
                    duplicate = key in seen
                    seen.add(key)
                except TypeError as exc:
                    raise yaml.constructor.ConstructorError(
                        None, None, "YAML keys must be scalars", key_node.start_mark) from exc
                if duplicate:
                    raise yaml.constructor.ConstructorError(
                        None, None, f"Duplicate YAML key: {key!r}", key_node.start_mark)
        return super().construct_mapping(node, deep=deep)

_UniqueSafeLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(?:[0-9][0-9_]*(?:\.[0-9_]*)?|\.[0-9_]+)[eE][-+]?[0-9]+$"),
    list("-+0123456789."),
)

def _validate_plain_values(value, active=None):
    """Portable scalar/list/mapping values only, including checkpoint inputs."""
    active = set() if active is None else active
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Configuration floats must be finite")
        return
    if not isinstance(value, (dict, list)):
        raise ValueError(f"Unsupported configuration value: {type(value).__name__}; quote YAML dates")
    identity = id(value)
    if identity in active:
        raise ValueError("Recursive YAML aliases are not supported")
    active.add(identity)
    try:
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise ValueError("Configuration mapping keys must be strings")
            children = value.values()
        else:
            children = value
        for child in children:
            _validate_plain_values(child, active)
    finally:
        active.remove(identity)


def normalize_model_config(config):
    """Validate the explicit, portable checkpoint/config-file schema."""
    if not isinstance(config, dict) or "target" not in config:
        raise ValueError("Model config must contain target, kwargs and optional pad_multiple")
    unknown = set(config) - {"schema_version", "target", "kwargs", "pad_multiple"}
    if unknown:
        raise ValueError(f"Unknown model configuration fields: {sorted(unknown)}")
    if config.get("schema_version", 1) != 1:
        raise ValueError("Unsupported model configuration schema_version")
    target = config["target"]
    if not isinstance(target, str) or target.count(":") != 1:
        raise ValueError("target must be a local module and class, e.g. net.DirMamba_arch:DirMamba")
    module_name, class_name = target.split(":")
    if (not module_name.startswith("net.") or not class_name.isidentifier()
            or not all(part.isidentifier() for part in module_name.split("."))):
        raise ValueError("target must name a class in a local net.* module")
    kwargs = config.get("kwargs", {})
    if not isinstance(kwargs, dict) or any(not isinstance(key, str) for key in kwargs):
        raise ValueError("kwargs must be a mapping of constructor arguments")
    kwargs = copy.deepcopy(kwargs)
    # Preserve checkpoints saved before the frequency-basis field was renamed.
    if target == "net.DirMamba_arch:DirMamba" and "prompt_len" in kwargs:
        old_count = kwargs.pop("prompt_len")
        if kwargs.setdefault("num_frequency_bases", old_count) != old_count:
            raise ValueError("Conflicting frequency-basis counts in model configuration")
    multiple = config.get("pad_multiple", 1)
    if type(multiple) is not int or multiple < 1:
        raise ValueError("pad_multiple must be a positive integer (1 disables padding)")
    result = dict(schema_version=1, target=target, kwargs=copy.deepcopy(kwargs), pad_multiple=multiple)
    _validate_plain_values(result)
    return result



def read_model_config(path):
    if isinstance(path, dict):
        return normalize_model_config(path)
    path = Path(path).expanduser()
    if path.suffix.lower() not in (".yaml", ".yml"):
        raise ValueError("Use a .yaml/.yml model configuration in options/.")
    if not path.is_absolute():
        path = PROJECT_DIR / path
    with path.open(encoding="utf-8-sig") as stream:
        try:
            value = yaml.load(stream, Loader=_UniqueSafeLoader)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid model YAML {path}: {exc}") from exc
    return normalize_model_config(value)


def _plain_yaml(value):
    if isinstance(value, dict):
        return {str(key): _plain_yaml(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_yaml(item) for item in value]
    if isinstance(value, (str, Path)):
        return str(value)
    return value


def write_yaml(path, value):
    """Write resolved configuration snapshots, never progress-bar output."""
    Path(path).write_text(yaml.safe_dump(_plain_yaml(value), sort_keys=False,
                                       allow_unicode=True), encoding="utf-8")


def default_model_config(kwargs=None):
    result = copy.deepcopy(_DEFAULT_SPEC)
    if kwargs is not None:
        result["kwargs"] = copy.deepcopy(kwargs)
    return normalize_model_config(result)


def checkpoint_model_config(checkpoint, requested=None):
    saved = checkpoint.get("hyper_parameters", {}).get("model_config")
    if not isinstance(saved, dict):
        raise ValueError("Checkpoint has no model_config; load the VIVNet prior through the model YAML")
    requested = read_model_config(requested) if requested is not None else None
    if "target" in saved:
        saved = normalize_model_config(saved)
        if requested is not None and requested != saved:
            raise ValueError("Model configuration does not match checkpoint. Use its saved configuration; "
                             "start a new experiment without --resume to change networks.")
        return saved
    if requested is None:
        raise ValueError("Legacy checkpoint does not record its architecture. Explicitly pass "
                         "--model_config options/DirMamba.yaml, "
                         "matching the network actually trained. "
                         "Use the checkpoint's constructor parameters in that YAML; do not guess by shape.")
    if requested["kwargs"] != saved:
        raise ValueError("Legacy checkpoint constructor parameters do not match model YAML kwargs")
    return requested


def resolve_training_model_config(opt):
    requested = read_model_config(opt.model_config)
    if opt.resume:
        from net.model import read_checkpoint
        return checkpoint_model_config(read_checkpoint(opt.resume), requested)
    return requested


