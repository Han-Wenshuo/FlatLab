#!/usr/bin/env python3
"""Check the repository layout without importing Isaac Sim."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-simulation-assets", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    from Env_Config.paths import asset_path, flat_object_path

    required_code = (
        ROOT / "manipulation_strategy_generator" / "train.py",
        ROOT / "robot_action_execution_module" / "train.py",
        ROOT / "Env_Config" / "paths.py",
    )
    missing = [path for path in required_code if not path.is_file()]
    if args.require_simulation_assets:
        required_assets = (
            Path(asset_path("robots", "franka", "franka.usd", must_exist=False)),
            Path(
                asset_path(
                    "scene",
                    "default_environment",
                    "default_environment.usd",
                    must_exist=False,
                )
            ),
            Path(asset_path("table", "willow", "wood.usd", must_exist=False)),
        )
        missing.extend(path for path in required_assets if not path.exists())
        for category in ("Book", "Fabric"):
            flat_object_path(category, category + "1")
    if missing:
        for path in missing:
            print(f"MISSING: {path}")
        return 1
    print("FlatLab repository layout: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
