"""Optional time-aligned demonstration recording."""

import os
from pathlib import Path

import numpy as np


class Demonstration:
    def __init__(self, env):
        self.frames = []
        self.env = env
        self.rng = np.random.default_rng(42)
        self.enabled = os.getenv("FLATLAB_DEMO") == "1"
        if self.enabled:
            self.step = env.world.step
            self.index = 0
            env.world.step = self.advance

    def advance(self, *args, **kwargs):
        result = self.step(*args, **kwargs)
        self.index += 1
        if self.index % 5 == 0:
            self.capture()
        return result

    def capture(self):
        camera = self.env.env_camera.camera
        rgb = camera.get_rgb()
        depth = camera.get_depth()
        points = np.asarray(camera.get_pointcloud())
        points = points[np.isfinite(points).all(axis=1)]
        if not len(points):
            raise ValueError("Empty camera point cloud")
        xyz = points[self.rng.choice(len(points), 2048, replace=len(points) < 2048)]
        robot = self.env.bimanual_franka
        arms = (robot.left_franka, robot.right_franka)
        self.frames.append(
            dict(
                timestamp=self.env.world.current_time,
                image=rgb[..., :3].copy(),
                depth=np.nan_to_num(depth).astype(np.float32),
                env_point_cloud=xyz.astype(np.float32),
                joint_state=np.concatenate([a.get_joint_positions() for a in arms]),
                joint_target=np.concatenate(
                    [a.get_applied_action().joint_positions for a in arms]
                ),
                ee_pose=np.stack([np.concatenate(a.get_cur_ee_pos()) for a in arms]),
            )
        )

    def save(self, directory):
        if not self.enabled:
            return
        self.env.world.step = self.step
        if len(self.frames) < 2:
            raise ValueError("Insufficient frames")
        data = {
            key: np.stack([row[key] for row in self.frames]) for key in self.frames[0]
        }
        if not (np.diff(data["timestamp"]) > 0).all():
            raise ValueError("Non-monotonic timestamps")
        data["action"] = data["joint_state"][1:]
        data["instruction"] = os.getenv("FLATLAB_INSTRUCTION", "Pick up the object.")
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path / "demonstration.npz", **data)
