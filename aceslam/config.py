import copy
from pathlib import Path
from typing import Any, Dict

import yaml


def deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str) -> Dict[str, Any]:
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}

    inherit_from = cfg.pop("inherit_from", None)
    if inherit_from:
        parent_path = Path(inherit_from)
        if not parent_path.is_absolute():
            parent_path = cfg_path.parent / parent_path
            if not parent_path.exists():
                parent_path = Path.cwd() / inherit_from
        cfg = deep_update(load_config(str(parent_path)), cfg)
    return cfg
