# simulation_app.close()
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

# load external package
import os
import sys
import numpy as np
import open3d as o3d
from termcolor import cprint
import threading
import re
import json

# load isaac-relevant package
from isaacsim.core.api.objects import FixedCuboid


# load custom package
sys.path.append(os.getcwd())
from env_config.paths import asset_path, flat_object_path
from env_config.base_env import BaseEnv
from env_config.flat_object.cloth import ParticleSheet
from env_config.robot.bimanual_franka import Bimanual_Franka
from env_config.camera.recording_camera import Recording_Camera
from env_config.room.real_ground import Real_Ground
from env_config.room.object_tools import set_prim_visible_group
from env_config.utils_project.code_tools import get_unique_filename
from env_config.utils_project.parse import parse_args_record
from env_config.utils_project.collision_group import CollisionGroup
from env_config.table.table import Table


from env_config.utils_project.object_contact_config import get_contact_config
from env_config.utils_project.point_cloud_manip import furthest_point_sampling


from env_config.utils_project.pos_ori import calculate_target_from_world_contact


def _to_serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_to_serializable(v) for v in value]
    if isinstance(value, dict):
        return {k: _to_serializable(v) for k, v in value.items()}
    return value


def _write_point_cloud_ply3(
    file_path: str,
    points_cloud,
    colors=None,
    save_or_not: bool = True,
    sample_flag: bool = True,
    sampled_point_num: int = 8192,
    real_time_watch: bool = False,
):
    """直接复用 Recording_Camera 风格：Open3D 写入，可选 FPS 下采样与可视化."""
    if points_cloud is None:
        return
    pts = np.asarray(points_cloud)
    if sample_flag:
        points_cloud, colors = furthest_point_sampling(
            points_cloud, colors, sampled_point_num
        )
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_cloud)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    if real_time_watch:
        o3d.visualization.draw_geometries([pcd])
    if save_or_not:
        o3d.io.write_point_cloud(file_path, pcd)


def _write_pose_txt(file_path: str, sample: dict):
    payload = {
        "joint_pos_L": _to_serializable(sample.get("joint_pos_L")),
        "joint_pos_R": _to_serializable(sample.get("joint_pos_R")),
        "ee_pose_L": _to_serializable(sample.get("ee_pose_L")),
        "ee_pose_R": _to_serializable(sample.get("ee_pose_R")),
    }
    with open(file_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=True, indent=2)


def save_mid_samples(samples, target_dir: str):
    if not samples:
        cprint("[Save] No callback samples captured; skip mid outputs", "yellow")
        return
    os.makedirs(target_dir, exist_ok=True)
    for name in os.listdir(target_dir):
        if name.startswith("Mid") and (
            name.endswith("_env.ply") or name.endswith("_pos.txt")
        ):
            try:
                os.remove(os.path.join(target_dir, name))
            except OSError:
                pass
    for idx, sample in enumerate(samples, start=1):
        env_path = os.path.join(target_dir, f"Mid{idx}_env.ply")
        pose_path = os.path.join(target_dir, f"Mid{idx}_pos.txt")
        _write_point_cloud_ply3(
            env_path,
            sample.get("env_point_cloud"),
            sample.get("env_point_cloud_color"),
        )
        _write_pose_txt(pose_path, sample)


class WearScarf_Env(BaseEnv):
    def __init__(
        self,
        pos: np.ndarray = None,
        ori: np.ndarray = None,
        usd_path: str = None,
        env_dx: float = 0.0,
        env_dy: float = 0.0,
        object_name: str = "Cutting_Board3",
        object_random_init: bool = False,
        ground_material_usd: str = None,
        record_video_flag: bool = False,
    ):
        # load BaseEnv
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
            gripper_open_position_nounits=np.array([0.05, 0.05]),
        )
        self.Table = Table(
            self.world,
            path=asset_path("table", "willow", "wood.usd"),
            position=[0.0, 0.02152, 0.0],
            orientation=[0.0, 0.0, 0.0],
            scale=np.array([0.0088, 0.0104, 0.01]),
        )

        self.object_name = object_name
        self.category_name = re.sub(r"\d+$", "", self.object_name)

        self.object = ParticleSheet(
            self.world,
            name=self.object_name,
            random_init=object_random_init,
            pos=np.array([0, 0.0, 0.8]),
            ori=np.array([0.0, 0.0, 0.0]),
            scale=np.array([0.8, 0.8, 0.8]),
            usd_path=flat_object_path(self.category_name, self.object_name),
            contact_offset=0.010,
            rest_offset=0.0075,
            particle_contact_offset=0.010,  # important parameter
            adhesion=0.5,  # important parameter
            adhesion_offset_scale=0.0,  # important parameter
            cohesion=0.0,  # important parameter
            particle_adhesion_scale=0.5,  # important parameter
            particle_friction_scale=0.1,  # important parameter
            friction=5.0,
            lift=0.00,  # important parameter
            gravity_scale=1.5,  # important parameter
            particle_mass=1e-2,  # important parameter
            # wind = 0,
            drag=3.5,
            damping=0.5,
            # surface_tension=0.4,
        )

        self.helper_path = ["/World/Table"]
        self.collisiongroup = CollisionGroup(
            self.world,
            helper_path=self.helper_path,
            garment=True,
            collide_with_garment=True,
            collide_with_robot=False,
        )

        self.recording_camera = Recording_Camera(
            camera_position=np.array([0.0, -5.04154, 3.61856]),
            camera_orientation=np.array([0.85717, 0.51504, 0.0, 0.0]),
            resolution=(2048, 1080),
            prim_path="/World/recording_camera",
        )
        if record_video_flag:
            self.thread_record = threading.Thread(
                target=self.recording_camera.collect_rgb_graph_for_video
            )
            self.thread_record.daemon = True

        self.recording_camera.initialize()
        self.obj_camera = Recording_Camera(
            camera_position=np.array([0.0, -3.1, 3.8]),
            camera_orientation=np.array([0.92388, 0.38268, 0.0, 0.0]),
            resolution=(600, 400),
            prim_path="/World/obj_camera",
        )
        self.env_camera = Recording_Camera(
            camera_position=np.array([0.0, -3.1, 3.8]),
            camera_orientation=np.array([0.92388, 0.38268, 0.0, 0.0]),
            resolution=(600, 400),
            prim_path="/World/env_camera",
        )

        self.obj_only_camera = Recording_Camera(
            camera_position=np.array([2.23, 0, 0.9]),
            camera_orientation=np.array([0.5, 0.5, 0.5, 0.5]),
            resolution=(600, 400),
            prim_path="/World/obj_only_camera",
        )

        self.franka_only_camera = Recording_Camera(
            camera_position=np.array([2.23, 0, 0.9]),
            camera_orientation=np.array([0.5, 0.5, 0.5, 0.5]),
            resolution=(600, 400),
            prim_path="/World/franka_only_camera",
        )
        cube = FixedCuboid(
            prim_path="/World/Cube",
            name="my_cube",
            position=np.array([-0.7, 0.0, 0.9]),
            scale=np.array([0.01, 0.01, 0.01]),
            color=np.array([0.0, 0.5, 1.0]),
        )
        self.env_pcd = None
        self.flat_object_pcd = None

        # initialize world
        self.reset()

        self.env_camera.initialize(
            segment_pc_enable=True,
            segment_prim_path_list=[f"/World/Garment", "/World/Table"],
        )

        self.obj_only_camera.initialize(
            segment_pc_enable=True, segment_prim_path_list=[f"/World/Garment"]
        )
        self.franka_only_camera.initialize(
            segment_pc_enable=True, segment_prim_path_list=[f"/World/Franka_Left"]
        )

        for i in range(100):
            self.step()

        cprint("World Ready!", "green", "on_green")

    def record_callback(self, step_size):
        if self.step_num % 60 == 0:
            joint_pos_L = self.bimanual_franka.left_franka.get_joint_positions()
            joint_pos_R = self.bimanual_franka.right_franka.get_joint_positions()
            joint_state = np.array([*joint_pos_L, *joint_pos_R])
            # cprint(f"joint_state: {joint_state}", "green", attrs=["bold"])

            self.callback_save_count += 1
            self.env_pcd, env_color = self.env_camera.get_point_cloud_data_from_segment(
                save_or_not=False,
                sample_flag=True,
                sampled_point_num=8192,
                real_time_watch=False,
            )

            pos_L, quat_L = self.bimanual_franka.left_franka.get_cur_ee_pos()
            pos_R, quat_R = self.bimanual_franka.right_franka.get_cur_ee_pos()
            ee_pose_L = np.array([*pos_L, *quat_L])
            ee_pose_R = np.array([*pos_R, *quat_R])
            # ee_pose = np.array([*pos_L, *quat_L, *pos_R, *quat_R])
            self.saving_data.append(
                {
                    "env_point_cloud": self.env_pcd,
                    "env_point_cloud_color": env_color,
                    "joint_pos_L": joint_pos_L,
                    "joint_pos_R": joint_pos_R,
                    "ee_pose_L": ee_pose_L,
                    "ee_pose_R": ee_pose_R,
                }
            )

        self.step_num += 1


def get_point_cloud(env):

    set_prim_visible_group(
        prim_path_list=["/World/Table", "/World/Franka_Left", "/World/Franka_Right"],
        visible=False,
    )
    for i in range(2):
        env.step()
    judge_flat_object_pcd, _ = env.obj_only_camera.get_point_cloud_data_from_segment(
        save_or_not=False,
        save_path=get_unique_filename(
            "data/Carry/train_data/judge_flat_object_pcd", extension=".ply"
        ),
        sampled_point_num=8192,
        real_time_watch=False,
    )
    set_prim_visible_group(
        prim_path_list=["/World/Table", "/World/Franka_Left", "/World/Franka_Right"],
        visible=True,
    )

    for i in range(10):
        env.step()

    set_prim_visible_group(
        prim_path_list=["/World/Table", "/World/Garment", "/World/Franka_Right"],
        visible=False,
    )
    for i in range(2):
        env.step()
    judge_flat_franka_pcd, _ = env.franka_only_camera.get_point_cloud_data_from_segment(
        save_or_not=False,
        save_path=get_unique_filename(
            "data/Carry/train_data/judge_flat_franka_pcd", extension=".ply"
        ),
        sampled_point_num=8192,
        real_time_watch=False,
    )
    set_prim_visible_group(
        prim_path_list=["/World/Table", "/World/Garment", "/World/Franka_Right"],
        visible=True,
    )

    return judge_flat_object_pcd, judge_flat_franka_pcd


def judge_pcd(judge_flat_object_pcd, judge_flat_franka_pcd):

    obj_z_max = float(np.max(judge_flat_object_pcd[:, 2]))
    franka_z_min = float(np.min(judge_flat_franka_pcd[:, 2]))
    cprint(
        f"[Info]: obj_z_max: {obj_z_max}, franka_z_min: {franka_z_min}",
        "blue",
        attrs=["bold"],
    )
    return obj_z_max > franka_z_min


def WearScarf(
    pos,
    ori,
    usd_path,
    env_dx,
    env_dy,
    object_name,
    ground_material_usd,
    data_collection_flag,
    record_video_flag,
    object_random_init=False,
    pos_index=None,
):

    env = WearScarf_Env(
        pos,
        ori,
        usd_path,
        env_dx,
        env_dy,
        object_name,
        object_random_init,
        ground_material_usd,
        record_video_flag,
    )

    cprint(
        f"[Info]: data_collection_flag: {data_collection_flag}", "green", attrs=["bold"]
    )
    cprint(f"[Info]: object_name: {object_name}", "green", attrs=["bold"])

    name_slug = (
        object_name
        or getattr(env, "object_name", None)
        or getattr(env.object, "name", None)
    )
    if not name_slug:
        raise ValueError(
            "object_name 未提供，且无法从环境推断对象名称；请通过 --object_name 显式传入"
        )
    name_slug = name_slug.lower()

    env.name_slug = name_slug
    env.pos_index = pos_index if pos_index is not None else 1
    env.callback_save_count = 0

    env.bimanual_franka.Gripper_Left_Open()
    cprint(f"[Info]: 夹爪打开", "white", attrs=["bold"])

    obj_pos_start, _ = env.object.garment.get_world_pose()

    task_name = "StrategyC_V2"
    if not os.path.exists(f"data/{task_name}/train_data/"):
        os.makedirs(f"data/{task_name}/train_data/")
    if not os.path.exists(f"data/{task_name}/pointcloud/"):
        os.makedirs(f"data/{task_name}/pointcloud/")

    if data_collection_flag:
        set_prim_visible_group(
            prim_path_list=["/World/Franka_Left", "/World/Franka_Right"], visible=False
        )
        for i in range(2):
            env.step()
        whole_point_cloud_pcd, whole_point_cloud_pcd_color = (
            env.env_camera.get_point_cloud_data_from_segment(
                save_or_not=False, sampled_point_num=8192, real_time_watch=False
            )
        )
        set_prim_visible_group(
            prim_path_list=["/World/Franka_Left", "/World/Franka_Right"], visible=True
        )
        cprint(f"[Info]: 获取初始环境点云", "white", attrs=["bold"])

    object_name_initial = getattr(env.object, "name", "None")
    contact_cfg = get_contact_config(object_name_initial)
    # contact_cfg = get_contact_config("Fabric1")
    c_target_position_left, _ = calculate_target_from_world_contact(
        contact_world_init=contact_cfg["contact_world_init_left"],
        initial_board_position=contact_cfg["initial_board_position"],
        initial_board_euler=contact_cfg.get("initial_board_euler"),
        initial_gripper_orientation_euler=contact_cfg.get(
            "initial_gripper_orientation_euler_left"
        ),
        current_board_position=env.object.my_position,
        current_board_euler=env.object.my_orientation,
    )
    from env_config.demonstration import Demonstration

    demo = Demonstration(env)
    c_target_position_right, _ = calculate_target_from_world_contact(
        contact_world_init=contact_cfg["contact_world_init_right"],
        initial_board_position=contact_cfg["initial_board_position"],
        initial_board_euler=contact_cfg.get("initial_board_euler"),
        initial_gripper_orientation_euler=contact_cfg.get(
            "initial_gripper_orientation_euler_right"
        ),
        current_board_position=env.object.my_position,
        current_board_euler=env.object.my_orientation,
    )

    c_target_orientation_left = np.array([-158.531, 1.167, 88.519])
    c_target_orientation_right = np.array([-179.653, 5.751, -179.268])

    e_mx = 0.05

    y_noise = round(np.random.uniform(-0.2, 0.2), 2)
    c_target_orientation_left[1] += y_noise
    c_target_orientation_right[1] += y_noise

    cprint(
        f"[Info]: c_target_position y 增加随机扰动: {y_noise}, 新值为: {c_target_orientation_left[1]}",
        "white",
    )

    cprint(f"[Info]: 右臂下落", "white", attrs=["bold"])
    env.bimanual_franka.Rmpflow_Right_Move(
        target_position=np.array(
            [c_target_position_right[0], c_target_position_right[1], 0.882]
        ),
        target_orientation=c_target_orientation_right,
    )
    env.bimanual_franka.Rmpflow_Right_Move(
        target_position=np.array(
            [c_target_position_right[0], c_target_position_right[1], 0.782]
        ),
        target_orientation=c_target_orientation_right,
    )

    cprint(f"[Info]: 单独采集右臂起始点的信息", "white")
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
    start_payload__r = {
        "joint_pos_L": _to_serializable(joint_pos_L),
        "joint_pos_R": _to_serializable(joint_pos_R),
        "ee_pose_L": _to_serializable(ee_pose_L),
        "ee_pose_R": _to_serializable(ee_pose_R),
    }

    c_target_position_left = c_target_position_left + np.array([e_mx * 0.3, 0.0, 0.0])

    env.bimanual_franka.Rmpflow_Left_Move(
        target_position=c_target_position_left,
        target_orientation=c_target_orientation_left,
    )

    cprint(f"[Info]: 单独采集右臂起始点的信息", "white")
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
        "joint_pos_L": _to_serializable(joint_pos_L),
        "joint_pos_R": _to_serializable(joint_pos_R),
        "ee_pose_L": _to_serializable(ee_pose_L),
        "ee_pose_R": _to_serializable(ee_pose_R),
    }
    env.start_pose_payload = start_payload

    if data_collection_flag:
        for i in range(2):
            env.step()
        env.record(task_name=f"{task_name}", stage_index=1)

    final_left_position = c_target_position_left

    # 5
    i = 1
    max_m_c = contact_cfg.get("max_m_c", 5)
    while i < max_m_c:
        new_left_position = c_target_position_left - np.array([0.03 * i, 0.0, 0.0])
        env.bimanual_franka.Rmpflow_Left_Move(
            target_position=new_left_position,
            target_orientation=c_target_orientation_left,
        )
        final_left_position = new_left_position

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
        "joint_pos_L": _to_serializable(joint_pos_L),
        "joint_pos_R": _to_serializable(joint_pos_R),
        "ee_pose_L": _to_serializable(ee_pose_L),
        "ee_pose_R": _to_serializable(ee_pose_R),
    }
    env.end_pose_payload = end_payload
    for i in range(2):
        env.step()
    if data_collection_flag:
        env.stop_record()

    # obj_pos_start, _ = env.object.garment.get_world_pose()

    cprint(f"[Info]: 右臂抬升", "white", attrs=["bold"])
    env.bimanual_franka.Rmpflow_Right_Move(
        target_position=np.array([-0.1, 0.0, 0.9]),
        target_orientation=np.array([-179.653, 5.751, -179.268]),
    )
    env.bimanual_franka.Rmpflow_Right_Move(
        target_position=np.array([-0.3, 0.0, 0.99]),
        target_orientation=np.array([-179.653, 5.751, -179.268]),
    )

    env.bimanual_franka.Gripper_Left_Close()
    cprint(f"[Info]: 左臂抬升", "white", attrs=["bold"])
    env.object.particle_material.set_gravity_scale(0.85)

    for i in range(1, 5):
        env.bimanual_franka.Rmpflow_Left_Move(
            target_position=final_left_position + np.array([0.0, 0.0, 0.05 * i]),
            target_orientation=c_target_orientation_left,
        )

    judge_flat_object_pcd, judge_flat_franka_pcd = get_point_cloud(env)
    success_flag = False
    success_flag = judge_pcd(judge_flat_object_pcd, judge_flat_franka_pcd)
    cprint(f"[Info]: success_flag: {success_flag}", "green", attrs=["bold"])

    if data_collection_flag and success_flag:
        pos_idx_final = (
            pos_index
            if pos_index is not None
            else (getattr(env, "pos_index", None) or 1)
        )
        outcome_flag = "T" if success_flag else "F"
        base_dir = os.path.join(
            os.environ.get("FLATLAB_TRIAL_ROOT", "data"),
            task_name,
            (
                os.environ.get("FLATLAB_SPLIT", "train")
                if outcome_flag == "T"
                else "failed"
            ),
            object_name,
        )
        record_dir = os.path.join(base_dir, f"record_{pos_idx_final}_{outcome_flag}")
        samples = getattr(env, "last_recorded_samples", [])
        save_mid_samples(samples, record_dir)

        demo.save(record_dir)
        os.makedirs(record_dir, exist_ok=True)
        # samples = getattr(env, "last_recorded_samples", [])
        # save_mid_samples(samples, record_dir)

        # start_payload__r

        _write_point_cloud_ply3(
            record_dir + f"/initial_env.ply",
            whole_point_cloud_pcd,
            whole_point_cloud_pcd_color,
        )

        if start_payload__r:
            _write_pose_txt(os.path.join(record_dir, "start_pos_r.txt"), start_payload)
            _write_pose_txt(os.path.join(record_dir, "end_pos_r.txt"), start_payload)

        start_payload = getattr(env, "start_pose_payload", None)
        if start_payload:
            _write_pose_txt(os.path.join(record_dir, "start_pos.txt"), start_payload)
        end_payload = getattr(env, "end_pose_payload", None)
        if end_payload:
            _write_pose_txt(os.path.join(record_dir, "end_pos.txt"), end_payload)
        cprint(f"[Info] Mid samples saved to {record_dir}", "green")

        # npz_path = env.record_to_npz()
        # os.makedirs(f"data/{task_name}/npz", exist_ok=True)
        # pos_idx_final = pos_index if pos_index is not None else (getattr(env, "pos_index", None) or 1)
        # target_npz = f"data/{task_name}/npz/{name_slug}_pos{pos_idx_final}.npz"
        # os.replace(npz_path, target_npz)

    for i in range(20):
        env.step()
    simulation_app.close()
    cprint(f"[Info]: Collection Finished!", "green", attrs=["bold"])
    return success_flag


if __name__ == "__main__":
    args = parse_args_record()

    # initial setting
    pos = np.array([0.0, 0.30, 0.65])
    ori = np.array([90.0, 0.0, 0.0])
    usd_path = None
    env_dx = 0.0
    env_dy = 0.0

    pos_index = None
    _pos_env = os.environ.get("POS_INDEX")
    if _pos_env and _pos_env.isdigit():
        pos_index = int(_pos_env)

    try:
        cprint(
            f"[Args] object_name={args.object_name} data_collection_flag={args.data_collection_flag} record_video_flag={args.record_video_flag} POS_INDEX={pos_index}",
            "yellow",
            attrs=["bold"],
        )
    except Exception:
        pass

    ok = WearScarf(
        pos,
        ori,
        usd_path,
        env_dx,
        env_dy,
        args.object_name,
        args.ground_material_usd,
        args.data_collection_flag,
        args.record_video_flag,
        args.object_random_init,
        pos_index,
    )

    if args.data_collection_flag:
        simulation_app.close()
        sys.exit(0 if ok else 1)
    else:
        while simulation_app.is_running():
            simulation_app.update()

simulation_app.close()
