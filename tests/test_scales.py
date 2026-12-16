"""Check the acquisition schedule without importing Isaac Sim."""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ScheduleTests(unittest.TestCase):
    def test_training_schedule(self):
        from manipulation_strategy_generator.data_collection.schedule import (
            load_scales_from_config,
        )

        cfg = ROOT / "Env_Config/Flat_Object/rigid_scales.json"
        labels = json.loads(
            (
                ROOT
                / "manipulation_strategy_generator/data_collection/train_labels.json"
            ).read_text()
        )
        keys = set()
        for name in json.loads(cfg.read_text()):
            if name == "Default":
                continue
            scales = load_scales_from_config(cfg, name, "Train")
            self.assertEqual(scales[0], [0.8] * 3)
            self.assertEqual(len(scales), 8)
            self.assertEqual(
                load_scales_from_config(cfg, name, "Test_Seen"), [[0.8] * 3]
            )
            keys.update(f"{name}_Scale{i}" for i in range(8))
        self.assertEqual(keys, {k for k in labels if "_Scale" in k})
        self.assertEqual(
            [list(labels.values()).count("Strategy_" + c) * 5 for c in "ABC"],
            [390, 600, 30],
        )
