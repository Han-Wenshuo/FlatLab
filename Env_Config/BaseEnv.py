import os
import sys
import numpy as np
import json
from termcolor import cprint

import omni.replicator.core as rep
from isaacsim.core.api import World
from isaacsim.core.api import SimulationContext
from isaacsim.core.utils.viewports import set_camera_view

sys.path.append(os.getcwd())
from Env_Config.Utils_Project.Code_Tools import get_unique_filename


class BaseEnv:
    def __init__(self) -> None:
        # set world
        self.world = World()
        # set scene
        self.scene = self.world.scene
        # set stage
        self.stage = self.world.scene.stage
        # set simulation context
        self.context = SimulationContext()
        # set physics context
        self.physics = self.world.get_physics_context()
        # set physics scene
        self.physics.enable_ccd(True)
        self.physics.enable_gpu_dynamics(True)
        self.physics.set_broadphase_type("gpu")
        self.physics.enable_stablization(True)
        self.physics.set_solver_type("TGS")
        self.physics.set_gpu_max_rigid_contact_count(10240000)
        self.physics.set_gpu_max_rigid_patch_count(10240000)
        # set camera prim view

        set_camera_view(
            eye=[0.0, -2.1, 2.5],
            target=[0.0, 1.1, 0.0],
            camera_prim_path="/OmniverseKit_Persp",
        )
        # set global light
        self.demo_light = rep.create.light(position=[0, 0, 0], light_type="dome")

        # set record flag
        self.record_flag = False
        # save recording data
        self.saving_data = []
        self.saving_data_replay = {}

        # keep last completed recording in python-native format
        self.last_recorded_samples = []

    def reset(self):
        self.world.reset()

    def step(self):
        self.world.step(render=True)

    def stop(self):
        self.world.stop()

    def play(self):
        self.world.play()

    def record(self, task_name: str, stage_index: int = 1):
        if self.record_flag == False:
            self.record_flag = True
            self.step_num = 0
            # create dir if not exist
            if not os.path.exists(f"Data/{task_name}/train_data/"):
                os.makedirs(f"Data/{task_name}/train_data/")
            if not os.path.exists(f"Data/{task_name}/train_data/{task_name}/"):
                os.makedirs(f"Data/{task_name}/train_data/{task_name}/")
            if stage_index == 1:
                self.record_task_name = task_name
            self.stage_index = stage_index
            # add record_callback
            self.context.add_physics_callback("record_callback", self.record_callback)

    def stop_record(self):
        if self.record_flag == True:
            self.record_flag = False
            # remove record_callback
            self.context.remove_physics_callback("record_callback")
            # save record_data to target file
            self.saving_data_replay[f"stage_{self.stage_index}"] = np.array(
                self.saving_data
            )

            self.last_recorded_samples = list(self.saving_data)
            # clear record data
            self.saving_data = []

    def record_to_npz(self, env_change: bool = False):

        record_file_name = get_unique_filename(
            f"Data/{self.record_task_name}/train_data/data", ".npz"
        )
        np.savez_compressed(record_file_name, **self.saving_data_replay)
        cprint(f"Record data saved to {record_file_name}", "green", "on_green")
        return record_file_name

    def record_to_json(self, env_change: bool = False):

        record_file_name = get_unique_filename(
            f"Data/{self.record_task_name}/train_data/data", ".json"
        )

        def json_serializer(obj):

            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.floating)):
                return obj.item()

            elif obj is None or isinstance(obj, (bool, str, int, float, list, dict)):
                return obj

            else:
                raise TypeError(f"Unsupported type: {type(obj)}, value: {obj}")

        if env_change:
            self.saving_data_replay.setdefault("env_dx", None)
            self.saving_data_replay.setdefault("env_dy", None)

        with open(record_file_name, "w", encoding="utf-8") as f:
            json.dump(
                self.saving_data_replay,
                f,
                default=json_serializer,
                ensure_ascii=False,
                indent=4,
            )

        cprint(f"Saved JSON: {record_file_name}", "green")
        return record_file_name

    def record_to_json_more(self, env_change: bool = False):

        record_file_name = get_unique_filename(
            f"Data/{self.record_task_name}/train_data/data", ".json"
        )

        def json_serializer(obj):

            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.floating)):
                return obj.item()

            elif obj is None or isinstance(obj, (bool, str, int, float, list, dict)):
                return obj

            else:
                raise TypeError(f"Unsupported type: {type(obj)}, value: {obj}")

        if env_change:
            self.saving_data_replay.setdefault("env_dx", None)
            self.saving_data_replay.setdefault("env_dy", None)

        with open(record_file_name, "w", encoding="utf-8") as f:
            json.dump(
                self.saving_data_replay,
                f,
                default=json_serializer,
                ensure_ascii=False,
                indent=4,
            )

        cprint(f"Saved JSON: {record_file_name}", "green")
        return record_file_name

    def replay(self, stage_index):
        # load data
        self.data = self.saving_data_replay[f"stage_{stage_index}"]
        # current timestep
        self.time_ptr = 0
        # whole length of data
        self.total_ticks = len(self.data)
        # add replay_callback
        self.context.add_physics_callback("replay_callback", self._replay_callback)

    def _replay_callback(self, step_size):
        if self.time_ptr < self.total_ticks:
            self.replay_callback(self.data, self.time_ptr)
            self.time_ptr += 1
        else:
            self.context.remove_physics_callback("replay_callback")

    def record_callback(self, step_size):
        """
        you can overwrite this function in specific env
        in order to satisfy personal record requirements
        """
        pass

    def replay_callback(self, data, time_ptr):
        """
        you can overwrite this function in specific env
        in order to satisfy personal replay requirements
        """
        pass
