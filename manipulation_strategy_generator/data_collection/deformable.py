from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import os
import sys
import random
import numpy as np
from termcolor import cprint

# Isaac / USD

# Project modules
from pathlib import Path
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
LABELS = json.loads(Path(__file__).with_name("train_labels.json").read_text())
from env_config.paths import asset_path, flat_object_path
from env_config.base_env import BaseEnv
from env_config.camera.recording_camera import Recording_Camera
from env_config.room.real_ground import Real_Ground
from env_config.table.table import Table
from env_config.flat_object.cloth import ParticleSheet
from env_config.flat_object.cloth import RigidSheet

import argparse

# -------------------- Args --------------------
parser = argparse.ArgumentParser()
parser.add_argument("object_type", type=str, help="Object category")
parser.add_argument("object_index", type=int, help="One-based index")
parser.add_argument(
    "--mode",
    type=str,
    choices=["Deformable", "Rigid"],
    default="Deformable",
    help="Physics mode",
)
parser.add_argument(
    "--split",
    type=str,
    default="train",
    choices=["train", "test_seen", "test_unseen"],
    help="Split",
)
parser.add_argument("--positions", type=int, default=5)
args = parser.parse_args()

OBJECT_TYPE = args.object_type
OBJECT_INDEX = args.object_index
MODE = args.mode
SPLIT = args.split  # train | test_seen | test_unseen

# -------------------- Helpers --------------------
VIEW_NAME = "view5"
VIEW5_POS = np.array([0.0, -3.1, 3.8])
VIEW5_ORI = np.array([0.92388, 0.38268, 0.0, 0.0])  # [w, x, y, z]
TABLE_WOOD_USD = asset_path("table", "willow", "wood.usd")

strategy = "Strategy_C"
if SPLIT == "train":
    strategy = LABELS.get(f"{OBJECT_TYPE}{OBJECT_INDEX}_{MODE}", strategy)

# RGB:   data/FlatLab/Data_op_RGB/<split>/Strategy_C/
# Depth: data/FlatLab/Data_op_Depth/<split>/Strategy_C/
# Env:   data/FlatLab/Data_op_PointCloud_Env/<split>/Strategy_C/
# Obj:   data/FlatLab/Data_op_PointCloud_Obj/<split>/Strategy_C/
RGB_DIR = os.path.join("data", "FlatLab", "Data_op_RGB", SPLIT, strategy)
DEPTH_DIR = os.path.join("data", "FlatLab", "Data_op_Depth", SPLIT, strategy)
PC_ENV_DIR = os.path.join("data", "FlatLab", "Data_op_PointCloud_Env", SPLIT, strategy)
PC_OBJ_DIR = os.path.join("data", "FlatLab", "Data_op_PointCloud_Obj", SPLIT, strategy)
for d in (RGB_DIR, DEPTH_DIR, PC_ENV_DIR, PC_OBJ_DIR):
    os.makedirs(d, exist_ok=True)

USD_PATH = flat_object_path(OBJECT_TYPE, f"{OBJECT_TYPE}{OBJECT_INDEX}")

POS_COUNT = args.positions
X_MIN, X_MAX = 0.15, 0.50
Y_MIN, Y_MAX = 0.00, 0.21
YAW_MIN, YAW_MAX = -10, 10
Z_FIXED = 0.90


def euler_to_quaternion(euler_deg, order: str = "xyz") -> np.ndarray:

    if order != "xyz":
        raise ValueError("Only xyz order is supported")
    roll_deg, pitch_deg, yaw_deg = (
        float(euler_deg[0]),
        float(euler_deg[1]),
        float(euler_deg[2]),
    )
    rx = np.radians(roll_deg) / 2.0
    ry = np.radians(pitch_deg) / 2.0
    rz = np.radians(yaw_deg) / 2.0

    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    w = cx * cy * cz - sx * sy * sz
    x = sx * cy * cz + cx * sy * sz
    y = cx * sy * cz - sx * cy * sz
    z = cx * cy * sz + sx * sy * cz
    return np.array([w, x, y, z], dtype=float)


def rand_pos_angle():

    x = 0.0
    y = 0.0
    z = 0.725 if MODE == "Rigid" else Z_FIXED
    yaw = int(round(random.uniform(YAW_MIN, YAW_MAX)))
    if MODE == "Rigid":
        return [x, y, z], [0.0, 0.0, float(yaw)]
    else:
        return [x, y, z], [0.8, 0.8, float(yaw)]


class DeformableVisionEnv(BaseEnv):
    def __init__(self):
        super().__init__()
        # Ground and single Wood table
        self.ground = Real_Ground(self.scene, visual_material_usd=None)
        self.table = Table(
            path=TABLE_WOOD_USD,
            position=[0.0, 0.0, 0.0],
            orientation=[0.0, 0.0, 0.0],
            scale=np.array([0.0088, 0.0104, 0.01]),
            world=self.world,
        )
        # view5 cameras
        self.object_camera5 = Recording_Camera(
            camera_position=VIEW5_POS,
            camera_orientation=VIEW5_ORI,
            resolution=(600, 400),
            prim_path=f"/World/object_camera5",
        )
        self.env_camera5 = Recording_Camera(
            camera_position=VIEW5_POS,
            camera_orientation=VIEW5_ORI,
            resolution=(600, 400),
            prim_path=f"/World/env_camera5",
        )

        if MODE == "Rigid":
            self.current_object = RigidSheet(
                world=self.world,
                path=USD_PATH,
                position=np.array([0.0, 0.0, 0.725]),
                orientation=np.array([0.0, 0.0, 0.0]),
                scale=np.array([0.8, 0.8, 0.8]),
            )
        else:
            self.current_object = ParticleSheet(
                self.world,
                pos=np.array([0.0, 0.0, 0.9]),
                ori=np.array([1.2, 1.2, 0.0]),
                scale=np.array([0.8, 0.8, 0.8]),
                usd_path=USD_PATH,
                contact_offset=0.010,
                rest_offset=0.0075,
                particle_contact_offset=0.010,  # important parameter
                adhesion=0.5,  # important parameter
                adhesion_offset_scale=0.0,  # important parameter
                cohesion=0.0,  # important parameter
                particle_adhesion_scale=0.5,  # important parameter
                particle_friction_scale=0.1,  # important parameter
                friction=5.0,
                lift=0.7,
                gravity_scale=1.5,  # important parameter
                particle_mass=1e-2,  # important parameter
            )

        self.reset()
        if MODE == "Rigid":
            self.object_camera5.initialize(
                depth_enable=True,
                segment_pc_enable=True,
                segment_prim_path_list=["/World/Garment"],
            )
            self.env_camera5.initialize(
                segment_pc_enable=True,
                segment_prim_path_list=["/World/Garment", "/World/Table"],
            )
        else:
            self.object_camera5.initialize(
                depth_enable=True,
                segment_pc_enable=True,
                segment_prim_path_list=["/World/Garment/garment"],
            )
            self.env_camera5.initialize(
                segment_pc_enable=True,
                segment_prim_path_list=["/World/Garment/garment", "/World/Table"],
            )
        for _ in range(30):
            self.step()
        cprint("[Env] Ready with Wood table and view5 camera", "green")

    def load_object(self, mode: str):
        pass

    def set_object_pose(self, position, orientation):

        self.current_object.set_world_poses(
            position=position, orientation=euler_to_quaternion(orientation)
        )


def collect(env: DeformableVisionEnv):

    base_name = f"{OBJECT_TYPE}{OBJECT_INDEX}"

    for pos_idx in range(1, POS_COUNT + 1):
        pos, ang_deg = rand_pos_angle()
        env.set_object_pose(pos, ang_deg)

        # stabilize
        for _ in range(200):
            env.step()

        mode_tag = MODE
        stem = f"{OBJECT_TYPE}_view5_{base_name}_{mode_tag}_Position{pos_idx}"
        rgb_path = os.path.join(RGB_DIR, f"{stem}_Wood_RGB.png")
        depth_path = os.path.join(DEPTH_DIR, f"{stem}_Wood_Depth.png")

        env.object_camera5.get_rgb_graph(save_or_not=True, save_path=rgb_path)
        env.object_camera5.get_depth_graph(save_or_not=True, save_path=depth_path)

        env.env_camera5.get_point_cloud_data_from_segment(
            save_or_not=True,
            save_path=os.path.join(PC_ENV_DIR, f"{stem}_Wood_Env.ply"),
            sample_flag=True,
            sampled_point_num=8192,
            real_time_watch=False,
        )

        from env_config.room.object_tools import set_prim_visible_group

        set_prim_visible_group(["/World/Table"], visible=False)
        for _ in range(50):
            env.step()
        env.object_camera5.get_point_cloud_data_from_segment(
            save_or_not=True,
            save_path=os.path.join(PC_OBJ_DIR, f"{stem}_Wood_Obj.ply"),
            sample_flag=True,
            sampled_point_num=2048,
            real_time_watch=False,
        )

        set_prim_visible_group(["/World/Table"], visible=True)
        for _ in range(100):
            env.step()
        cprint(
            f"[SAVE] {mode_tag} P{pos_idx} -> RGB:{rgb_path} Depth:{depth_path} Env/Obj PLY",
            "cyan",
        )

    for _ in range(5):
        env.step()


if __name__ == "__main__":
    try:
        if not os.path.isfile(USD_PATH):
            raise FileNotFoundError(f"Missing USD: {USD_PATH}")

        env = DeformableVisionEnv()
        collect(env)

        simulation_app.close()
    except Exception as e:
        import traceback

        cprint(f"[Error] {e}", "red")
        traceback.print_exc()
        try:
            simulation_app.close()
        except Exception:
            pass
        sys.exit(1)
