import copy
import importlib
import inspect
from pathlib import Path

import torch
from torch import nn

from utils.options import PROJECT_DIR, normalize_model_config


def _model_class(target):
    module_name, class_name = target.split(":")
    return getattr(importlib.import_module(module_name), class_name)


def build_model(config):
    model_type = _model_class(config["target"])
    if not inspect.isclass(model_type) or not issubclass(model_type, nn.Module):
        raise TypeError(f"{config['target']} must be a torch.nn.Module class")
    return model_type(**copy.deepcopy(config["kwargs"]))


def read_checkpoint(path):
    kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False
    checkpoint = torch.load(path, **kwargs)
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a checkpoint dictionary")
    return checkpoint


def network_source_paths(config):
    """Collect model source files for the training snapshot."""
    config = normalize_model_config(config)
    model_type = _model_class(config["target"])
    selected = Path(inspect.getsourcefile(model_type)).resolve()
    net_root = (PROJECT_DIR / "net").resolve()
    if not selected.is_relative_to(net_root):
        raise ValueError("Selected model class must be defined in the project's net directory")
    sources = sorted(net_root.rglob("*.py"))
    return [selected] + [path for path in sources if path.resolve() != selected]
