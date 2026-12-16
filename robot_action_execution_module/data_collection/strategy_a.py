"""Stage 1 push-and-grasp data collection for rigid flat objects.

Run this module with Isaac Sim's ``python.sh``.  It produces one labelled
trajectory directory per object/position pair and exits with:

* ``0``: task succeeded and ``record_<pos>_T`` was written;
* ``1``: task failed and no training sample was written;
* ``2``: RMPflow diverged or got stuck; no T/F sample was written.

Example:
    ``$ISAACSIM_PYTHON robot_action_execution_module/data_collection/strategy_a.py \
        --object-name Book1 --task-name StrategyA_V2 --pos-index 1 \
        --collect-data true --record-video false --randomize-object true``
"""

# Isaac Sim must be initialized before importing Omniverse-dependent modules.
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import argparse
import json
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
from termcolor import cprint

# Make imports and relative asset/data paths independent of the launch directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env_config.paths import asset_path, flat_object_path
from env_config.base_env import BaseEnv
from env_config.robot.bimanual_franka import Bimanual_Franka, RMPFlowPlanningError
from env_config.camera.recording_camera import Recording_Camera
from env_config.room.real_ground import Real_Ground
from env_config.room.object_tools import set_prim_visible_group
from env_config.table.table import Table
from env_config.utils_project.object_contact_config import get_contact_config
from env_config.utils_project.point_cloud_manip import furthest_point_sampling
from env_config.utils_project.pos_ori import calculate_target_from_world_contact
from env_config.utils_project.transforms import Rotation
from env_config.flat_object.flat_object import Rigid_Flat_Object


def to_serializable(value: Any) -> Any:
    """Convert NumPy values recursively so they can be written as JSON."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [to_serializable(item) for item in value]
    if isinstance(value, dict):
        return {key: to_serializable(item) for key, item in value.items()}
    return value


def write_point_cloud_ply(
    file_path: Path,
    points: np.ndarray,
    colors: np.ndarray | None,
    sampled_point_count: int = 8192,
) -> None:
    """Downsample an RGB point cloud and write it as a PLY file."""
    if points is None:
        raise ValueError("Cannot write a point cloud because no points were captured")

    points = np.asarray(points)
    if colors is None:
        colors = np.zeros_like(points)
    points, colors = furthest_point_sampling(points, colors, sampled_point_count)

    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(points)
    point_cloud.colors = o3d.utility.Vector3dVector(colors)
    if not o3d.io.write_point_cloud(str(file_path), point_cloud):
        raise OSError(f"Failed to write point cloud: {file_path}")


def write_pose_json(file_path: Path, sample: dict[str, Any]) -> None:
    """Write one recorded robot state as formatted JSON."""
    payload = {
        "joint_pos_L": to_serializable(sample.get("joint_pos_L")),
        "joint_pos_R": to_serializable(sample.get("joint_pos_R")),
        "ee_pose_L": to_serializable(sample.get("ee_pose_L")),
        "ee_pose_R": to_serializable(sample.get("ee_pose_R")),
    }
    with file_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=True, indent=2)


def save_mid_samples(samples: list[dict[str, Any]], target_dir: Path) -> None:
    """Write recorded pose samples, replacing Mid files from a previous retry."""
    target_dir.mkdir(parents=True, exist_ok=True)
    if not samples:
        cprint("[Save] No callback samples captured; skip mid outputs", "yellow")
        return
    for path in target_dir.iterdir():
        name = path.name
        if name.startswith("Mid") and (
            name.endswith("_env.ply") or name.endswith("_pos.txt")
        ):
            try:
                path.unlink()
            except OSError:
                pass
    for idx, sample in enumerate(samples, start=1):
        write_pose_json(target_dir / f"Mid{idx}_pos.txt", sample)


class Stage1PushGraspEnv(BaseEnv):
    """Isaac Sim scene and recording callback for one Stage 1 trial."""

    def __init__(
        self,
        object_name: str,
        object_random_init: bool,
        ground_material_usd: str | None,
        record_video_flag: bool,
    ) -> None:
        super().__init__()

        self.ground = Real_Ground(
            self.scene,
            visual_material_usd=ground_material_usd,
        )

        self.bimanual_franka = Bimanual_Franka(
            self.world,
            left_pos=np.array([0.57325, 0.52302, 0.52954]),
            left_ori=np.array([0.0, 0.0, -135.0]),
            left_franka_scale=np.array([1.0, 1.0, 1.0]),
            right_pos=np.array([-0.57325, 0.52302, 0.52954]),
            right_ori=np.array([0.0, 0.0, -45.0]),
            right_franka_scale=np.array([1.0, 1.0, 1.0]),
        )

        table_asset_path = Path(asset_path("table", "willow", "wood.usd"))
        if not table_asset_path.is_file():
            raise FileNotFoundError(f"Table USD asset not found: {table_asset_path}")
        self.Table = Table(
            self.world,
            path=str(table_asset_path),
            position=[0.0, 0.02152, 0.0],
            orientation=[0.0, 0.0, 0.0],
            scale=np.array([0.0088, 0.0104, 0.01]),
        )

        self.object_name = object_name
        category_name = re.sub(r"\d+$", "", self.object_name)

        object_asset_path = Path(flat_object_path(category_name, self.object_name))
        if not object_asset_path.is_file():
            raise FileNotFoundError(f"Object USD asset not found: {object_asset_path}")
        self.object = Rigid_Flat_Object(
            self.world,
            name=self.object_name,
            path=str(object_asset_path),
            random_init=object_random_init,
            scale=np.array([0.8, 0.8, 1]),
        )

        self.env_camera = Recording_Camera(
            camera_position=np.array([0.0, -3.1, 3.8]),
            camera_orientation=np.array([0.92388, 0.38268, 0.0, 0.0]),
            resolution=(600, 400),
            prim_path="/World/env_camera",
        )

        self.recording_camera = Recording_Camera(
            camera_position=np.array([0.0, -5.04154, 3.61856]),
            camera_orientation=np.array([0.85717, 0.51504, 0.0, 0.0]),
            resolution=(2048, 1080),
            prim_path="/World/recording_camera",
        )
        self.reset()

        if record_video_flag:
            self.thread_record = threading.Thread(
                target=self.recording_camera.collect_rgb_graph_for_video
            )
            self.thread_record.daemon = True

        self.recording_camera.initialize()

        self.env_camera.initialize(
            segment_pc_enable=True,
            segment_prim_path_list=[
                f"/World/Rigid_Flat_Object/{self.object_name}",
                "/World/Table",
            ],
        )

        for _ in range(100):
            self.step()

        cprint("[info]: World Ready!", "white", attrs=["bold"])

    def record_callback(self, _step_size: float) -> None:
        """Store robot states every 60 physics steps while recording is enabled."""
        if self.step_num % 60 == 0:
            joint_pos_L = self.bimanual_franka.left_franka.get_joint_positions()
            joint_pos_R = self.bimanual_franka.right_franka.get_joint_positions()

            pos_L, quat_L = self.bimanual_franka.left_franka.get_cur_ee_pos()
            pos_R, quat_R = self.bimanual_franka.right_franka.get_cur_ee_pos()
            ee_pose_L = np.array([*pos_L, *quat_L])
            ee_pose_R = np.array([*pos_R, *quat_R])
            self.saving_data.append(
                {
                    "joint_pos_L": joint_pos_L,
                    "joint_pos_R": joint_pos_R,
                    "ee_pose_L": ee_pose_L,
                    "ee_pose_R": ee_pose_R,
                }
            )

        self.step_num += 1


def run_stage1_trial(
    *,
    object_name: str,
    ground_material_usd: str | None,
    data_collection_flag: bool,
    record_video_flag: bool,
    object_random_init: bool,
    task_name: str,
    output_dir: Path,
    pos_index: int,
) -> bool:
    """Run one push-and-grasp attempt and save a T/F sample when applicable."""
    env = Stage1PushGraspEnv(
        object_name,
        object_random_init,
        ground_material_usd,
        record_video_flag,
    )
    from env_config.demonstration import Demonstration

    demo = Demonstration(env)

    env.bimanual_franka.raise_on_rmp_failure = True

    cprint(f"[Info] collect_data={data_collection_flag}", "green")
    cprint(f"[Info] record_video={record_video_flag}", "green")
    cprint(f"[Info] object={object_name}, pos_index={pos_index}", "green")

    env.bimanual_franka.Gripper_Left_Open()
    env.object.set_mass(0.05)
    z_height = 0.7731

    if record_video_flag:
        env.thread_record.start()
        cprint("[Info]: record video start", "green", attrs=["bold"])

    task_dir = output_dir / task_name
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "pointcloud").mkdir(parents=True, exist_ok=True)

    # Capture the initial environment cloud without the robot arms.
    set_prim_visible_group(
        prim_path_list=["/World/Franka_Left", "/World/Franka_Right"],
        visible=False,
    )
    for _ in range(2):
        env.step()

    initial_env_points, initial_env_colors = (
        env.env_camera.get_point_cloud_data_from_segment(
            save_or_not=False,
            sampled_point_num=8192,
            real_time_watch=False,
        )
    )
    set_prim_visible_group(
        prim_path_list=["/World/Franka_Left", "/World/Franka_Right"],
        visible=True,
    )

    contact_cfg = get_contact_config(env.object.name)

    c_target_position, _ = calculate_target_from_world_contact(
        contact_world_init=contact_cfg["contact_world_init"],
        initial_board_position=contact_cfg["initial_board_position"],
        initial_board_euler=contact_cfg.get("initial_board_euler"),
        initial_gripper_orientation_euler=contact_cfg.get(
            "initial_gripper_orientation_euler"
        ),
        current_board_position=env.object.my_position,
        current_board_euler=env.object.my_orientation,
    )

    # The push phase deliberately uses a table-aligned fixed orientation.
    c_target_orientation = np.array([-179.631, 0.308, 2.640])

    obj_pos, _ = env.object.rigid_form.get_world_pose()
    secure_min = 0.61462 - 0.03
    secure_max = 0.61462 - 0.01
    e_mx = 0.05
    c_x = c_target_position[0] - 0.6 * e_mx

    if data_collection_flag:
        for _ in range(2):
            env.step()
        env.record(task_name=f"{task_name}", stage_index=1)

    env.bimanual_franka.Rmpflow_Left_Move(
        target_position=np.array([c_x, c_target_position[1], 0.85]),
        target_orientation=c_target_orientation,
    )

    y_noise = 0.02
    if "Disk" in object_name:
        y_noise = round(np.random.uniform(-0.03, 0.03), 2)

    c_target_position[1] += y_noise
    gripper_current_position = np.array([c_x, c_target_position[1], z_height])

    env.bimanual_franka.Rmpflow_Left_Move(
        target_position=gripper_current_position,
        target_orientation=c_target_orientation,
    )

    obj_x = obj_pos[0]

    current_obj_x = obj_x
    i = 1
    fatal_error_flag = False
    while current_obj_x < secure_min:
        if i == 1:
            cprint("[Info] Capturing the initial robot state", "white")
            joint_pos_L = env.bimanual_franka.left_franka.get_joint_positions()
            joint_pos_R = env.bimanual_franka.right_franka.get_joint_positions()
            pos_L, quat_L = env.bimanual_franka.left_franka.get_cur_ee_pos()
            pos_R, quat_R = env.bimanual_franka.right_franka.get_cur_ee_pos()
            ee_pose_L = np.array([*pos_L, *quat_L])
            ee_pose_R = np.array([*pos_R, *quat_R])
            env.saving_data_replay["start_joint_pos_L"] = joint_pos_L
            env.saving_data_replay["start_joint_pos_R"] = joint_pos_R
            env.saving_data_replay["start_ee_pose_L"] = ee_pose_L
            env.saving_data_replay["start_ee_pose_R"] = ee_pose_R
            start_payload = {
                "joint_pos_L": to_serializable(joint_pos_L),
                "joint_pos_R": to_serializable(joint_pos_R),
                "ee_pose_L": to_serializable(ee_pose_L),
                "ee_pose_R": to_serializable(ee_pose_R),
            }
            env.start_pose_payload = start_payload
            for _ in range(2):
                env.step()
        obj_pos, _ = env.object.rigid_form.get_world_pose()
        current_left_gripper_pos, left_quat = (
            env.bimanual_franka.left_franka.get_cur_ee_pos()
        )
        gripper_pos_to_object = current_left_gripper_pos + Rotation(
            left_quat, np.array([0.0, 0.0, 0.1])
        )
        table_pos, _ = env.Table.rigid_form.get_world_pose()

        if table_pos[2] - obj_pos[2] > 0.4:
            cprint("[Error] Object left the table", "red")
            fatal_error_flag = True
            break
        if (
            gripper_pos_to_object[1] - table_pos[1] > 0.8
            or gripper_pos_to_object[0] - table_pos[0] > 0.8
        ):
            cprint("[Error] Gripper moved too far from the table", "red")
            fatal_error_flag = True
            break
        if (
            gripper_pos_to_object[1] - obj_pos[1] > 0.8
            or gripper_pos_to_object[0] - obj_pos[0] > 0.8
        ):
            cprint("[Error] Gripper moved too far from the object", "red")
            fatal_error_flag = True
            break

        gripper_current_position = np.array(
            [c_x + i * e_mx, c_target_position[1], z_height]
        )

        if gripper_current_position[0] >= secure_max:
            break
        env.bimanual_franka.Rmpflow_Left_Move(
            target_position=gripper_current_position,
            target_orientation=c_target_orientation,
        )

        obj_pos, _ = env.object.rigid_form.get_world_pose()
        current_obj_x = obj_pos[0]
        current_left_gripper_pos, left_quat = (
            env.bimanual_franka.left_franka.get_cur_ee_pos()
        )
        gripper_pos_to_object = current_left_gripper_pos + Rotation(
            left_quat, np.array([0.0, 0.0, 0.1])
        )

        if (
            abs(gripper_pos_to_object[1] - obj_pos[1]) > 0.3
            or abs(gripper_pos_to_object[0] - obj_pos[0]) > 0.3
        ):
            cprint("[Error] Gripper moved too far from the object", "red")
            fatal_error_flag = True
            break

        i += 1

    joint_pos_L = env.bimanual_franka.left_franka.get_joint_positions()
    joint_pos_R = env.bimanual_franka.right_franka.get_joint_positions()
    pos_L, quat_L = env.bimanual_franka.left_franka.get_cur_ee_pos()
    pos_R, quat_R = env.bimanual_franka.right_franka.get_cur_ee_pos()
    ee_pose_L = np.array([*pos_L, *quat_L])
    ee_pose_R = np.array([*pos_R, *quat_R])
    env.saving_data_replay["end_joint_pos_L"] = joint_pos_L
    env.saving_data_replay["end_joint_pos_R"] = joint_pos_R
    env.saving_data_replay["end_ee_pose_L"] = ee_pose_L
    env.saving_data_replay["end_ee_pose_R"] = ee_pose_R
    end_payload = {
        "joint_pos_L": to_serializable(joint_pos_L),
        "joint_pos_R": to_serializable(joint_pos_R),
        "ee_pose_L": to_serializable(ee_pose_L),
        "ee_pose_R": to_serializable(ee_pose_R),
    }
    env.end_pose_payload = end_payload
    for _ in range(2):
        env.step()
    if data_collection_flag:
        env.stop_record()
    for _ in range(2):
        env.step()

    if not fatal_error_flag:
        obj_pos, _ = env.object.rigid_form.get_world_pose()

        env.bimanual_franka.Rmpflow_Left_Move(
            target_position=np.array(
                [
                    gripper_current_position[0] - 0.008,
                    gripper_current_position[1] - 0.008,
                    z_height,
                ]
            ),
            target_orientation=c_target_orientation,
        )
        env.bimanual_franka.Rmpflow_Left_Move(
            target_position=np.array(
                [
                    gripper_current_position[0] - 0.005,
                    gripper_current_position[1] - 0.005,
                    0.85,
                ]
            ),
            target_orientation=c_target_orientation,
        )
        env.bimanual_franka.Gripper_Left_Open()

        env.bimanual_franka.Rmpflow_Left_Move(
            target_position=np.array([0.85, 0.0, 0.85]),
            target_orientation=c_target_orientation,
        )
        cprint("[Info] Lateral move completed", "green")

        grasp_orientation = np.array(
            [-91.314, 1.700, 88.261 + env.object.my_orientation[2]]
        )
        env.bimanual_franka.Rmpflow_Left_Move(
            target_position=np.array([0.9, 0.0, 0.85]),
            target_orientation=grasp_orientation,
        )
        cprint("[Info] Wrist rotation completed", "green")
        env.bimanual_franka.Rmpflow_Left_Move(
            target_position=np.array([0.9, 0.0, 0.77]),
            target_orientation=grasp_orientation,
        )
        cprint("[Info] Descent completed", "green")
        env.bimanual_franka.Rmpflow_Left_Move(
            target_position=np.array([0.8, obj_pos[1], 0.77]),
            target_orientation=grasp_orientation,
        )
        env.bimanual_franka.Rmpflow_Left_Move(
            target_position=np.array([0.7, obj_pos[1], 0.77]),
            target_orientation=grasp_orientation,
        )
        env.bimanual_franka.Rmpflow_Left_Move(
            target_position=np.array([0.63276, obj_pos[1], 0.77]),
            target_orientation=grasp_orientation,
        )

        cprint("[Info] Pre-grasp move completed", "green")
        env.bimanual_franka.Gripper_Left_Close()
        if data_collection_flag:
            env.stop_record()
        cprint("[Info] Grasp completed", "green")
        env.bimanual_franka.Rmpflow_Left_Move(
            target_position=np.array([0.63276, obj_pos[1], 1.0]),
            target_orientation=grasp_orientation,
        )

    else:
        if data_collection_flag:
            env.stop_record()
        cprint("[Info] Skipping grasp after a fatal push-stage error", "yellow")

    obj_pos, _ = env.object.rigid_form.get_world_pose()
    current_left_gripper_pos, left_quat = (
        env.bimanual_franka.left_franka.get_cur_ee_pos()
    )
    gripper_pos_to_object = current_left_gripper_pos + Rotation(
        left_quat, np.array([0.0, 0.0, 0.1])
    )
    table_pos, _ = env.Table.rigid_form.get_world_pose()

    dist_gripper_to_obj = np.linalg.norm(gripper_pos_to_object - obj_pos)
    success_flag = False

    if (
        obj_pos[2] - table_pos[2] > 0.5
        and dist_gripper_to_obj < 0.8
        and gripper_pos_to_object[2] - table_pos[2] > 0.4
        and not fatal_error_flag
    ):
        success_flag = True
        cprint("[Info] Stage 1 task succeeded", "green")
    else:
        cprint("[Info] Stage 1 task failed", "red")

    if data_collection_flag and success_flag:
        outcome_flag = "T" if success_flag else "F"
        record_dir = (
            task_dir
            / (
                os.environ.get("FLATLAB_SPLIT", "train")
                if outcome_flag == "T"
                else "failed"
            )
            / object_name
            / f"record_{pos_index}_{outcome_flag}"
        )
        demo.save(record_dir)
        samples = getattr(env, "last_recorded_samples", [])
        save_mid_samples(samples, record_dir)

        write_point_cloud_ply(
            record_dir / "initial_env.ply",
            initial_env_points,
            initial_env_colors,
        )

        start_payload = getattr(env, "start_pose_payload", None)
        if start_payload:
            write_pose_json(record_dir / "start_pos.txt", start_payload)
        end_payload = getattr(env, "end_pose_payload", None)
        if end_payload:
            write_pose_json(record_dir / "end_pos.txt", end_payload)
        cprint(f"[Info] Mid samples saved to {record_dir}", "green")

    if record_video_flag:
        try:
            env.recording_camera.capture = False
            if hasattr(env, "thread_record") and env.thread_record.is_alive():
                env.thread_record.join(timeout=2)
        except Exception as exc:
            cprint(f"[video-thread] stop failed: {exc}", "red")

    if record_video_flag:
        sub_folder = "success" if success_flag else "fail"
        video_dir = task_dir / "Video" / sub_folder
        video_dir.mkdir(parents=True, exist_ok=True)
        video_path = video_dir / f"{object_name}_pos{pos_index}.mp4"
        env.recording_camera.create_mp4(str(video_path))

    for _ in range(20):
        env.step()
    for _ in range(150):
        env.step()
    return success_flag


def parse_bool(value: str | bool) -> bool:
    """Parse a command-line boolean in a predictable, case-insensitive way."""
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "t", "yes", "y"}:
        return True
    if normalized in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("expected one of: true, false, 1, 0, yes, no")


def positive_int(value: str) -> int:
    """Parse a positive sample index."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse Stage 1 options; legacy underscore options remain supported."""
    default_pos_index = os.environ.get("POS_INDEX", "1")
    if not default_pos_index.isdigit() or int(default_pos_index) <= 0:
        default_pos_index = "1"

    parser = argparse.ArgumentParser(
        description="Collect one Stage 1 rigid-object push-and-grasp trajectory.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--object-name",
        "--object_name",
        dest="object_name",
        default="Book1",
        help="Object asset name, for example Book1 or Disk2.",
    )
    parser.add_argument(
        "--task-name",
        "--task_name",
        default=os.environ.get("TASK_NAME", "StrategyA_V2"),
        help="Dataset task directory name.",
    )
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("FLATLAB_TRIAL_ROOT", str(PROJECT_ROOT / "data")),
        help="Directory that contains task dataset directories.",
    )
    parser.add_argument(
        "--pos-index",
        "--pos_index",
        type=positive_int,
        default=positive_int(default_pos_index),
        help="Positive index used in record and video file names.",
    )
    parser.add_argument(
        "--collect-data",
        "--data-collection-flag",
        "--data_collection_flag",
        dest="collect_data",
        type=parse_bool,
        default=False,
        metavar="BOOL",
        help="Write labelled T/F data artifacts.",
    )
    parser.add_argument(
        "--record-video",
        "--record-video-flag",
        "--record_video_flag",
        dest="record_video",
        type=parse_bool,
        default=False,
        metavar="BOOL",
        help="Capture and encode an MP4 video.",
    )
    parser.add_argument(
        "--randomize-object",
        "--object-random-init",
        "--object_random_init",
        dest="randomize_object",
        type=parse_bool,
        default=False,
        metavar="BOOL",
        help="Enable the object's configured random initialization.",
    )
    parser.add_argument(
        "--ground-material-usd",
        "--ground_material_usd",
        default=None,
        help="Optional USD path for the ground visual material.",
    )
    return parser.parse_args(argv)


def validate_identifier(value: str, label: str) -> str:
    """Reject path-like task and object names before they reach output paths."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError(
            f"{label} must contain only letters, numbers, underscores, or hyphens: {value!r}"
        )
    return value


def main(argv: list[str] | None = None) -> int:
    """Run one Stage 1 trial and translate its result into a process exit code."""
    args = parse_args(argv)
    try:
        object_name = validate_identifier(args.object_name, "object name")
        task_name = validate_identifier(args.task_name, "task name")
        output_dir = Path(args.output_dir).expanduser()
        if not output_dir.is_absolute():
            output_dir = PROJECT_ROOT / output_dir

        cprint(
            "[Args] "
            f"object={object_name} task={task_name} pos={args.pos_index} "
            f"collect_data={args.collect_data} record_video={args.record_video}",
            "yellow",
        )
        success = run_stage1_trial(
            object_name=object_name,
            ground_material_usd=args.ground_material_usd,
            data_collection_flag=args.collect_data,
            record_video_flag=args.record_video,
            object_random_init=args.randomize_object,
            task_name=task_name,
            output_dir=output_dir,
            pos_index=args.pos_index,
        )
        if args.collect_data:
            return 0 if success else 1

        while simulation_app.is_running():
            simulation_app.update()
        return 0
    except RMPFlowPlanningError as exc:
        # Planning failures are invalid trials, not task-failure (F) samples.
        cprint(f"[Abort] Discard sample without T/F: {exc}", "red")
        return 2
    finally:
        simulation_app.close()


if __name__ == "__main__":
    sys.exit(main())
