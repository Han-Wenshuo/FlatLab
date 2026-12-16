import json
from pathlib import Path


def normalize_scale_entry(entry):
    try:
        if isinstance(entry, (int, float)):
            s = float(entry)
            return [s, s, s]
        if isinstance(entry, (list, tuple)):
            arr = list(map(float, entry))
            if len(arr) == 2:
                return [arr[0], arr[1], 0.8]
            if len(arr) >= 3:
                return [arr[0], arr[1], arr[2]]
    except Exception:
        pass
    return [0.8, 0.8, 0.8]


def load_scales_from_config(
    cfg_path: str, object_type: str, split: str, object_index: int | None = None
):
    cfg = json.loads(Path(cfg_path).read_text())
    node = cfg.get(f"{object_type}{object_index}", cfg.get(object_type, {}))
    extras = node.get("Train", node.get("scales", [])) if split == "Train" else []
    return [[0.8] * 3] + [normalize_scale_entry(x) for x in extras]
