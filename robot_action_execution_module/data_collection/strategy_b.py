# simulation_app.close()
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

# load external package
import os
import sys
import numpy as np
import open3d as o3d
from termcolor import cprint
import re
import threading
import json

# load isaac-relevant package
from pxr import Gf
from isaacsim.core.api.objects import FixedCuboid

# load custom package
sys.path.append(os.getcwd())
from Env_Config.paths import asset_path, flat_object_path
from Env_Config.BaseEnv import BaseEnv
from Env_Config.Robot.Bimanual_Franka import Bimanual_Franka
from Env_Config.Camera.Recording_Camera import Recording_Camera
from Env_Config.Room.Real_Ground import Real_Ground
from Env_Config.Room.Object_Tools import set_prim_visible_group
from Env_Config.Utils_Project.Code_Tools import get_unique_filename
from Env_Config.Utils_Project.Parse import parse_args_record
from Env_Config.Utils_Project.Point_Cloud_Manip import furthest_point_sampling
from Env_Config.Utils_Project.Object_Contact_Config import get_contact_config
from Env_Config.Table.Table import Table


from Env_Config.Flat_Object.Flat_Object import Rigid_Flat_Object


from Env_Config.Utils_Project.Pos_Ori import (
    calculate_target_from_world_contact,
    get_xy_move_from_angle,
    euler_degrees_to_quaternion,
)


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

        self.scene = self.world.get_physics_context()._physics_scene
        # set gravity
        self.scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0, 0.0, -1))
        self.scene.CreateGravityMagnitudeAttr().Set(5.5)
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
        category_name = re.sub(r"\d+$", "", self.object_name)
        self.object = Rigid_Flat_Object(
            self.world,
            name=self.object_name,
            path=flat_object_path(category_name, self.object_name),
            random_init=object_random_init,
            type=2,
            scale=np.array([0.8, 0.8, 1]),
        )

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
        self.recording_camera = Recording_Camera(
            camera_position=np.array([0.0, -5.04154, 3.61856]),
            camera_orientation=np.array([0.85717, 0.51504, 0.0, 0.0]),
            resolution=(2048, 1080),
            prim_path="/World/recording_camera",
        )
        cube = FixedCuboid(
            prim_path="/World/Cube",
            name="my_cube",
            position=np.array([-0.7, 0.0, 0.9]),
            scale=np.array([0.01, 0.01, 0.01]),
            color=np.array([0.0, 0.5, 1.0]),
        )
        self.judge_camera = Recording_Camera(
            camera_position=np.array([2.23, 0, 0.9]),
            camera_orientation=np.array([0.5, 0.5, 0.5, 0.5]),
            resolution=(600, 400),
            prim_path="/World/obj_only_camera",
        )

        self.env_pcd = None
        self.flat_object_pcd = None
        self.saved_callback_files = []

        self.name_slug = (self.object_name or "").lower()
        self.pos_index = None
        self.callback_save_count = 0

        self.reset()

        if record_video_flag:
            self.thread_record = threading.Thread(
                target=self.recording_camera.collect_rgb_graph_for_video
            )
            self.thread_record.daemon = True

        self.recording_camera.initialize()

        # cprint(
        #     f"[Debug] obj_camera.initialize object_name={self.object_name}, segment_prim_path_list={[f'/World/Rigid_Flat_Object/{self.object_name}']}",
        #     "yellow",
        #     attrs=["bold"],
        # )
        self.obj_camera.initialize(
            segment_pc_enable=True,
            segment_prim_path_list=[f"/World/Rigid_Flat_Object/{self.object_name}"],
        )

        self.judge_camera.initialize(
            segment_pc_enable=True,
            segment_prim_path_list=[
                f"/World/Rigid_Flat_Object/{self.object_name}",
                "/World/Table",
            ],
        )

        self.env_camera.initialize(
            segment_pc_enable=True,
            segment_prim_path_list=[
                f"/World/Rigid_Flat_Object/{self.object_name}",
                "/World/Table",
            ],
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
        if self.step_num % 5 == 0:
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
    # set_prim_visible_group(prim_path_list=["/World/Rigid_Flat_Object","/World/Franka_Left","/World/Franka_Right"], visible=False)
    for i in range(2):
        env.step()
    judge_flat_object_pcd, _ = env.obj_only_camera.get_point_cloud_data_from_segment(
        save_or_not=False, sampled_point_num=8192, real_time_watch=False
    )
    set_prim_visible_group(
        prim_path_list=["/World/Table", "/World/Franka_Left", "/World/Franka_Right"],
        visible=True,
    )

    for i in range(10):
        env.step()

    return judge_flat_object_pcd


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

    # env = WearScarf_Env(pos, ori, usd_path, env_dx, env_dy, ground_material_usd, record_video_flag)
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
    cprint(f"[Info]: record_video_flag: {record_video_flag}", "green", attrs=["bold"])
    cprint(f"[Info]: object_name: {object_name}", "green", attrs=["bold"])

    # desk_point = get_point_cloud(env)
    # obj_z_max = np.max(desk_point[:, 2])
    # cprint(f"object z max:{obj_z_max}", "yellow", attrs=["bold"])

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

    object_name_initial = getattr(env.object, "name", "None")
    contact_cfg = get_contact_config(object_name_initial)
    env.name_slug = name_slug
    env.pos_index = pos_index if pos_index is not None else 1
    env.callback_save_count = 0

    env.bimanual_franka.Gripper_Both_Open()

    # Box  0.1
    # Cutting_Board 0.01

    # Board1

    env.object.set_mass(contact_cfg.get("mass", 0.08))

    cprint(f"{env.object.get_mass()}")

    # object z max:0.7599190473556519

    if record_video_flag:
        env.thread_record.start()
        cprint("record video start", "green", attrs=["bold"])

    pcd_files_main = []
    video_path = None
    npz_path = None

    task_name = "StrategyB_V2"
    if not os.path.exists(f"Data/{task_name}/train_data/"):
        os.makedirs(f"Data/{task_name}/train_data/")
    if not os.path.exists(f"Data/{task_name}/pointcloud/"):
        os.makedirs(f"Data/{task_name}/pointcloud/")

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
    from Env_Config.demonstration import Demonstration

    demo = Demonstration(env)
    set_prim_visible_group(
        prim_path_list=["/World/Franka_Left", "/World/Franka_Right"], visible=True
    )

    # contact_cfg = get_contact_config("Cutting_Board3")
    c_target_position_left, c_target_orientation_left = (
        calculate_target_from_world_contact(
            contact_world_init=contact_cfg["contact_world_init_left"],
            initial_board_position=contact_cfg["initial_board_position"],
            initial_board_euler=contact_cfg.get("initial_board_euler"),
            initial_gripper_orientation_euler=contact_cfg.get(
                "initial_gripper_orientation_euler_left"
            ),
            current_board_position=env.object.my_position,
            current_board_euler=env.object.my_orientation,
        )
    )
    c_target_position_right, c_target_orientation_right = (
        calculate_target_from_world_contact(
            contact_world_init=contact_cfg["contact_world_init_right"],
            initial_board_position=contact_cfg["initial_board_position"],
            initial_board_euler=contact_cfg.get("initial_board_euler"),
            initial_gripper_orientation_euler=contact_cfg.get(
                "initial_gripper_orientation_euler_right"
            ),
            current_board_position=env.object.my_position,
            current_board_euler=env.object.my_orientation,
        )
    )

    cprint(f"[Info]: 移动到物体两侧准别接触", "white", attrs=["bold"])

    e_mx, e_my = get_xy_move_from_angle(env.object.my_orientation[2], 0.05)
    left_target_position_x = c_target_position_left[0] + 0.6 * e_mx
    left_target_position_y = c_target_position_left[1] + 0.6 * e_my

    right_target_position_x = c_target_position_right[0] - 0.6 * e_mx
    right_target_position_y = c_target_position_right[1] - 0.6 * e_my

    # cprint(f"[Debug]: env.object.my_orientation[2]: {env.object.my_orientation[2]}, env.object.my_orientation: {env.object.my_orientation}", "yellow", attrs=["bold"])
    # c_target_orientation_left = np.array([180, 0, 0]) + env.object.my_orientation[2]
    # c_target_orientation_right = np.array([-180, 0, -180])+ env.object.my_orientation[2]

    cprint(f"[Info]: 移动到安全距离 ", "white", attrs=["bold"])
    env.bimanual_franka.Rmpflow_Both_Move(
        left_target_position=np.array(
            [left_target_position_x + 0.05, left_target_position_y, 0.9]
        ),
        right_target_position=np.array(
            [right_target_position_x - 0.05, right_target_position_y, 0.9]
        ),
        left_target_orientation=c_target_orientation_left,
        right_target_orientation=c_target_orientation_right,
    )

    cprint(f"[Info]: test_model_start ", "white", attrs=["bold"])
    env.bimanual_franka.Rmpflow_Both_Move(
        left_target_position=np.array(
            [
                left_target_position_x + 0.05,
                left_target_position_y,
                c_target_position_left[2],
            ]
        ),
        right_target_position=np.array(
            [
                right_target_position_x - 0.05,
                right_target_position_y,
                c_target_position_right[2],
            ]
        ),
        left_target_orientation=c_target_orientation_left,
        right_target_orientation=c_target_orientation_right,
    )

    # board_pos, _ = env.object.rigid_form.get_world_pose()
    # v_left = c_target_position_left - board_pos
    # v_right = c_target_position_right - board_pos
    # angle_left = np.degrees(np.arctan2(v_left[1], v_left[0]))
    # angle_right = np.degrees(np.arctan2(v_right[1], v_right[0]))

    # new_euler_deg_l = apply_incremental_euler(
    #     c_target_orientation_left,
    #     np.array([tilt_angle, angle_left, 0.0]),
    #     frame="tilt",
    # )
    # new_euler_deg_r = apply_incremental_euler(
    #     c_target_orientation_right,
    #     np.array([tilt_angle, angle_right, 0.0]),
    #     frame="tilt",
    # )

    new_euler_deg_l = c_target_orientation_left + np.array([0.0, 20, 0.0])
    new_euler_deg_r = c_target_orientation_right + np.array([0.0, 20, 0.0])

    # y_noise = round(np.random.uniform(-0.2, 0.21), 2)
    # # y_noise = 0.01

    # left_target_position_y += y_noise
    # right_target_position_y += y_noise

    #     # -0.3357
    #     left_target_orientation=new_euler_deg_l,
    #     right_target_orientation=new_euler_deg_r
    # )

    final_left_x = c_target_position_left[0]
    final_right_x = c_target_position_right[0]

    e_mx, e_my = get_xy_move_from_angle(
        env.object.my_orientation[2], contact_cfg.get("move_x", 0.015)
    )

    left_euler = new_euler_deg_l
    right_euler = new_euler_deg_r

    left_euler_4 = euler_degrees_to_quaternion(
        left_euler[0], left_euler[1], left_euler[2]
    )
    right_euler_4 = euler_degrees_to_quaternion(
        right_euler[0], right_euler[1], right_euler[2]
    )

    cur_lx = float(left_target_position_x + 0.05)
    cur_rx = float(right_target_position_x - 0.05)
    cur_ly = float(left_target_position_y)
    cur_ry = float(right_target_position_y)

    # fixed_z = 0.775
    # fixed_z = 0.78 # Box1
    fixed_z = c_target_position_left[2]  # Box1

    contact_detected = False
    max_iters = 1000

    # e_mx = 0.01
    cprint(
        f"[Info]: 开始内收推进new_euler_deg_r:{new_euler_deg_r}", "red", attrs=["bold"]
    )
    for i in range(max_iters):
        cprint(f"[Info]: 内收推进循环第 {i} 步", "white", attrs=["bold"])

        next_lx = cur_lx - e_mx
        next_rx = cur_rx + e_mx

        if new_euler_deg_r[2] >= 0:
            code = env.bimanual_franka.Rmpflow_Both_Move(
                left_target_position=(np.array([next_lx, cur_ly - e_my, fixed_z])),
                right_target_position=(np.array([next_rx, cur_ry + e_my, fixed_z])),
                left_target_orientation=new_euler_deg_l,
                right_target_orientation=new_euler_deg_r,
            )
        else:
            code = env.bimanual_franka.Rmpflow_Both_Move(
                left_target_position=(np.array([next_lx, cur_ly + e_my, fixed_z])),
                right_target_position=(np.array([next_rx, cur_ry - e_my, fixed_z])),
                left_target_orientation=new_euler_deg_l,
                right_target_orientation=new_euler_deg_r,
            )

        env.world.step()

        if int(code) == int(100):
            cprint("[Info]: 检测到接触", "green", attrs=["bold"])
            contact_detected = True
            cprint(f"[Info]: 单独采集起始点的信息", "white")

            # env_pcd, env_color = env.env_camera.get_point_cloud_data_from_segment(
            #     save_or_not=False,
            #     sample_flag=True,
            #     sampled_point_num=8192,
            #     real_time_watch=False,
            # )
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
                # "env_point_cloud": env_pcd,
                # "env_point_cloud_color": env_color,
                "joint_pos_L": _to_serializable(joint_pos_L),
                "joint_pos_R": _to_serializable(joint_pos_R),
                "ee_pose_L": _to_serializable(ee_pose_L),
                "ee_pose_R": _to_serializable(ee_pose_R),
            }
            env.start_pose_payload = start_payload
            if data_collection_flag:
                env.stop_record()
            for i in range(2):
                env.step()
            break

        cur_lx, cur_rx = next_lx, next_rx

        if (abs(cur_lx - final_left_x) < 1e-6) and (abs(cur_rx - final_right_x) < 1e-6):
            cprint(
                "✗ 未检测到接触，已到达设定的最内侧目标。请检查木板位置/阈值。", "red"
            )
            break

    #     return False

    cprint(f"[Info]: 抬升", "green", attrs=["bold"])
    before_z = float(env.object.rigid_form.get_world_pose()[0][2])
    lift_result = env.bimanual_franka.Rmpflow_Both_Move(
        left_target_position=(np.array([next_lx, cur_ly, fixed_z + 0.02])),
        right_target_position=(np.array([next_rx, cur_ry, fixed_z + 0.02])),
        # left_target_position=(np.array([next_lx, cur_ly, fixed_z])),
        # right_target_position=(np.array([next_rx, cur_ry, fixed_z])),
        left_target_orientation=new_euler_deg_l,
        right_target_orientation=new_euler_deg_r,
    )

    obj_pos, _ = env.object.rigid_form.get_world_pose()
    pos_e, _ = env.bimanual_franka.left_franka.get_cur_ee_pos()
    table_pos, _ = env.Table.rigid_form.get_world_pose()

    dist_gripper_to_obj = np.linalg.norm(pos_e - obj_pos)

    success_flag = False

    obj_point = get_point_cloud(env)
    obj_z_min = np.min(obj_point[:, 2])
    cprint(f"object z min:{obj_z_min}", "yellow", attrs=["bold"])

    # Distinguish controller convergence from object motion under contact.
    rise = float(obj_pos[2]) - before_z
    print(
        f"[Lift] contact={contact_detected} controller={lift_result} rise_m={rise:.6f} min_z={obj_z_min:.6f}"
    )
    if contact_detected and (lift_result is True or rise >= 0.01):
        if obj_z_min - 0.7603 > 0.0001:
            success_flag = True
            cprint("WearScarf Task Success! 任务成功", "green")
        else:
            cprint("WearScarf Task Fail!", "red")

    #         success_flag = True

    #     else:
    #         cprint("WearScarf Task Fail!", "red")

    if data_collection_flag:
        for i in range(2):
            env.step()
        judge_point_cloud_pcd, judge_point_cloud_pcd_color = (
            env.judge_camera.get_point_cloud_data_from_segment(
                save_or_not=False, sampled_point_num=8192, real_time_watch=False
            )
        )

    #     success_flag = False

    if data_collection_flag and success_flag:
        pos_idx_final = (
            pos_index
            if pos_index is not None
            else (getattr(env, "pos_index", None) or 1)
        )
        outcome_flag = "T" if success_flag else "F"
        base_dir = os.path.join(
            os.environ.get("FLATLAB_TRIAL_ROOT", "Data"),
            task_name,
            (
                os.environ.get("FLATLAB_SPLIT", "train")
                if outcome_flag == "T"
                else "failed"
            ),
            object_name,
        )
        record_dir = os.path.join(base_dir, f"record_{pos_idx_final}_{outcome_flag}")

        demo.save(record_dir)
        os.makedirs(record_dir, exist_ok=True)
        # samples = getattr(env, "last_recorded_samples", [])
        # save_mid_samples(samples, record_dir)

        _write_point_cloud_ply3(
            record_dir + f"/initial_env.ply",
            whole_point_cloud_pcd,
            whole_point_cloud_pcd_color,
        )

        _write_point_cloud_ply3(
            record_dir + f"/judge_env.ply",
            judge_point_cloud_pcd,
            judge_point_cloud_pcd_color,
        )

        start_payload = getattr(env, "start_pose_payload", None)
        if start_payload:
            _write_pose_txt(os.path.join(record_dir, "start_pos.txt"), start_payload)
        if start_payload:
            _write_pose_txt(os.path.join(record_dir, "end_pos.txt"), start_payload)

    if record_video_flag:
        try:
            env.recording_camera.capture = False
            if hasattr(env, "thread_record") and env.thread_record.is_alive():
                env.thread_record.join(timeout=2)
        except Exception as e:
            cprint(f"[video-thread] stop failed: {e}", "red")

    if record_video_flag:
        sub_folder = "success" if success_flag else "fail"
        video_dir = f"Data/{task_name}/Video/{sub_folder}"

        os.makedirs(video_dir, exist_ok=True)

        if pos_index is not None:
            video_path = f"{video_dir}/{object_name}_pos{pos_index}.mp4"
        else:
            video_path = get_unique_filename(f"{video_dir}/{name_slug}", ".mp4")

        env.recording_camera.create_mp4(video_path)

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

    # WearScarf(pos, ori, usd_path, env_dx, env_dy, args.ground_material_usd, args.data_collection_flag, args.record_video_flag)

    if args.data_collection_flag:
        simulation_app.close()
        sys.exit(0 if ok else 1)
    else:
        while simulation_app.is_running():
            simulation_app.update()

simulation_app.close()
