"""Repository-relative asset path resolution."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSET_ROOT = Path(os.environ.get("FLATLAB_ASSETS", REPO_ROOT / "assets")).expanduser()
ASSET_ROOT = (REPO_ROOT / ASSET_ROOT).resolve()


def asset_path(*parts: str, must_exist: bool = True) -> str:
    """Return a path below ``assets/`` or ``$FLATLAB_ASSETS``."""
    path = ASSET_ROOT.joinpath(*parts).resolve()
    if not path.exists():
        legacy = {
            ("robots", "franka", "franka.usd"): ("Robots", "franka", "franka.usd"),
            ("scene", "default_environment", "default_environment.usd"): (
                "Scene",
                "Collected_default_environment",
                "default_environment.usd",
            ),
            ("table", "willow", "wood.usd"): ("Table", "Collected_Willow", "Wood.usd"),
        }.get(parts)
        if legacy:
            candidate = ASSET_ROOT.joinpath(*legacy)
            if candidate.is_file():
                return str(candidate.resolve())
    if must_exist and not path.exists():
        raise FileNotFoundError(
            f"FlatLab asset not found: {path}. See assets/README.md for setup."
        )
    return str(path)


def flat_object_path(category: str, instance: str) -> str:
    """Resolve both the legacy and Hugging Face FlatLab asset layouts."""
    object_root = ASSET_ROOT / "Flat_Object"
    candidates = (
        object_root
        / "Flat-Object-Assets"
        / category
        / instance
        / "simready_usd"
        / f"{instance}.usd",
        object_root / "Flat-Object-Assets" / category / instance / f"{instance}.usd",
        object_root / category / instance / "simready_usd" / f"{instance}.usd",
        object_root / category / instance / f"{instance}.usd",
        object_root / category / f"{instance}.usd",
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate.resolve())
    rendered = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        f"Could not find {instance} in the FlatLab asset library. Tried:\n{rendered}"
    )
