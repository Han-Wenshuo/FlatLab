import os
import numpy as np
import open3d as o3d
import imageio
import av
import time
from termcolor import cprint

import omni.replicator.core as rep
from isaacsim.sensors.camera import Camera
from isaacsim.core.utils.rotations import euler_angles_to_quat

from env_config.utils_project.code_tools import get_unique_filename
from env_config.utils_project.point_cloud_manip import furthest_point_sampling
from env_config.paths import REPO_ROOT


class Recording_Camera:
    def __init__(
        self,
        camera_position: np.ndarray = np.array([0.0, 6.0, 2.6]),
        camera_orientation: np.ndarray = np.array([0, 20.0, -90.0, 0]),
        frequency=20,
        resolution=(640, 480),
        prim_path="/World/recording_camera",
        ori_type="quat",
    ):
        self.camera_position = camera_position
        self.camera_orientation = camera_orientation
        self.frequency = frequency
        self.resolution = resolution
        self.camera_prim_path = prim_path
        self.capture = True

        if ori_type == "angle":
            self.camera = Camera(
                prim_path=self.camera_prim_path,
                position=self.camera_position,
                orientation=euler_angles_to_quat(self.camera_orientation, degrees=True),
                frequency=self.frequency,
                resolution=self.resolution,
            )
            self.camera.set_world_pose(
                self.camera_position,
                euler_angles_to_quat(self.camera_orientation, degrees=True),
                camera_axes="usd",
            )
        elif ori_type == "quat":
            self.camera = Camera(
                prim_path=self.camera_prim_path,
                position=self.camera_position,
                orientation=self.camera_orientation,
                frequency=self.frequency,
                resolution=self.resolution,
            )
            self.camera.set_world_pose(
                self.camera_position, self.camera_orientation, camera_axes="usd"
            )

    def initialize(
        self,
        depth_enable: bool = True,
        segment_pc_enable: bool = False,
        segment_prim_path_list=None,
    ):

        self.video_frame = []
        self.camera.initialize()

        self.camera.add_distance_to_image_plane_to_frame()

        if segment_pc_enable:
            for path in segment_prim_path_list:
                semantic_type = "class"
                semantic_label = path.split("/")[-1]
                prim_path = path
                rep.modify.semantics([(semantic_type, semantic_label)], prim_path)

            self.render_product = rep.create.render_product(
                self.camera_prim_path, [600, 400]
            )
            self.annotator = rep.AnnotatorRegistry.get_annotator("pointcloud")
            self.annotator.attach(self.render_product)
            self.annotator_semantic = rep.AnnotatorRegistry.get_annotator(
                "semantic_segmentation"
            )
            self.annotator_semantic.attach(self.render_product)

    def get_rgb_graph(
        self,
        save_or_not: bool = False,
        save_path: str = get_unique_filename(
            base_filename=f"./image", extension=".png"
        ),
    ):
        data = self.camera.get_rgb()
        if save_or_not:
            arr = data

            if np.issubdtype(arr.dtype, np.floating):
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                if arr.max() <= 1.0:
                    arr = arr * 255.0
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            elif arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            imageio.imwrite(save_path, arr)
        return data

    def get_depth_graph(
        self,
        save_or_not: bool = False,
        save_path: str = get_unique_filename(
            base_filename=f"./image", extension=".png"
        ),
    ):
        data = self.camera.get_depth()
        if save_or_not:
            depth = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
            depth_mm = depth * 1000.0
            depth_mm = np.clip(depth_mm, 0, 65535).astype(np.uint16)
            imageio.imwrite(save_path, depth_mm)
        return data

    def get_point_cloud_data_from_segment(
        self,
        save_or_not: bool = False,
        save_path: str = get_unique_filename(base_filename=f"./pc", extension=".pcd"),
        sample_flag: bool = True,
        sampled_point_num: int = 2048,
        real_time_watch: bool = False,
    ):
        self.data = self.annotator.get_data()
        self.point_cloud = np.array(self.data["data"])
        pointRgb = np.array(self.data["info"]["pointRgb"].reshape((-1, 4)))
        self.colors = np.array(pointRgb[:, :3] / 255.0)
        if sample_flag:
            self.point_cloud, self.colors = furthest_point_sampling(
                self.point_cloud, self.colors, sampled_point_num
            )

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(self.point_cloud)
        pcd.colors = o3d.utility.Vector3dVector(self.colors)
        if real_time_watch:
            o3d.visualization.draw_geometries([pcd])
        if save_or_not:
            o3d.io.write_point_cloud(save_path, pcd)
        return self.point_cloud, self.colors

    def get_pointcloud_from_depth(
        self,
        show_original_pc_online: bool = False,
        sample_flag: bool = True,
        sampled_point_num: int = 2048,
        show_downsample_pc_online: bool = False,
    ):
        point_cloud = self.camera.get_pointcloud()
        if show_original_pc_online:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(point_cloud)
            o3d.visualization.draw_geometries([pcd])
        mask = point_cloud[:, 2] > 0.005
        point_cloud = point_cloud[mask]
        if sample_flag:
            down_sampled_point_cloud = furthest_point_sampling(
                point_cloud, colors=None, n_samples=sampled_point_num
            )
            if show_downsample_pc_online:
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(down_sampled_point_cloud)
                o3d.visualization.draw_geometries([pcd])
            down_sampled_point_cloud = np.hstack(
                (
                    down_sampled_point_cloud,
                    np.zeros((down_sampled_point_cloud.shape[0], 3)),
                )
            )
            return down_sampled_point_cloud
        else:
            point_cloud = np.hstack((point_cloud, np.zeros((point_cloud.shape[0], 3))))
            return point_cloud

    def collect_rgb_graph_for_video(self):
        while self.capture:
            data = self.camera.get_rgb()
            if len(data):
                self.video_frame.append(data)
            time.sleep(0.1)
        cprint("RGB capture stopped", "green")

    def create_gif(self, save_path=None):
        self.capture = False
        if save_path is None:
            base = REPO_ROOT / "outputs" / "replays" / "animation"
            save_path = get_unique_filename(str(base), ".gif")
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with imageio.get_writer(save_path, mode="I", duration=0.1) as writer:
            for frame in self.video_frame:
                writer.append_data(frame)

        print(f"GIF saved to {save_path}")
        self.video_frame.clear()

    def create_mp4(self, save_path=None, fps: int = 10):
        self.capture = False
        if save_path is None:
            base = REPO_ROOT / "outputs" / "replays" / "animation"
            save_path = get_unique_filename(str(base), ".mp4")
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        container = av.open(save_path, mode="w")
        stream = container.add_stream("h264", rate=fps)
        stream.width = self.resolution[0]
        stream.height = self.resolution[1]
        stream.pix_fmt = "yuv420p"

        for frame in self.video_frame:
            frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
            packet = stream.encode(frame)
            if packet:
                container.mux(packet)

        packet = stream.encode(None)
        if packet:
            container.mux(packet)

        container.close()

        cprint(f"MP4 saved to {save_path}", "green", "on_green")
        self.video_frame.clear()
