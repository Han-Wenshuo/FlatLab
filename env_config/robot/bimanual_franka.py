import os
import sys
import numpy as np
from termcolor import cprint

from isaacsim.core.api import World
from isaacsim.core.utils.rotations import euler_angles_to_quat

sys.path.append(os.getcwd())
from env_config.robot.franka import Franka
from env_config.utils_project.transforms import Rotation


class RMPFlowPlanningError(RuntimeError):
    """Raised when an RMPflow move fails and the sample must be discarded."""


class Bimanual_Franka:
    def __init__(
        self,
        world: World,
        left_pos,
        left_ori,
        right_pos,
        right_ori,
        left_franka_scale=np.array([1.0, 1.0, 1.0]),
        right_franka_scale=np.array([1.0, 1.0, 1.0]),
        gripper_open_position_nounits=np.array([0.05, 0.05]),
    ):
        self.world = world

        self.raise_on_rmp_failure = False

        self.left_franka = Franka(
            world,
            left_pos,
            left_ori,
            robot_name="Franka_Left",
            scale=left_franka_scale,
            gripper_open_position_nounits=gripper_open_position_nounits,
        )
        self.right_franka = Franka(
            world,
            right_pos,
            right_ori,
            robot_name="Franka_Right",
            scale=right_franka_scale,
            gripper_open_position_nounits=gripper_open_position_nounits,
        )

        self.left_pre_error = 0.0
        self.left_error_nochange_epoch = 0

        self.right_pre_error = 0.0
        self.right_error_nochange_epoch = 0

    def Gripper_Both_Open(self):

        self.left_franka.gripper.open()
        self.right_franka.gripper.open()
        for i in range(20):
            self.world.step(render=True)
        cprint("[Info]: Gripper_Both_Open", "white", attrs=["bold"])

    def Gripper_Both_Close(self):

        self.left_franka.gripper.close()
        self.right_franka.gripper.close()
        for i in range(20):
            self.world.step(render=True)
        cprint("Gripper_Both_Close", "green")

    def Gripper_Left_Open(self):

        self.left_franka.gripper.open()
        for i in range(20):
            self.world.step(render=True)
        cprint("Gripper_Left_Open", "green")

    def Gripper_Left_Close(self):

        self.left_franka.gripper.close()
        for i in range(20):
            self.world.step(render=True)
        cprint("Gripper_Left_Close", "green")

    def Gripper_Right_Open(self):

        self.right_franka.gripper.open()
        for i in range(20):
            self.world.step(render=True)
        cprint("Gripper_Right_Open", "green")

    def Gripper_Right_Close(self):

        cprint("Gripper_Right_Close  Be ready", "green")

        self.right_franka.gripper.close()
        cprint("Gripper_Right_Close OK", "green")
        for i in range(20):
            self.world.step(render=True)
        cprint("Gripper_Right_Close", "green")

    def Rmpflow_Left_Move(
        self,
        target_position,
        target_orientation=np.array([180.0, 0.0, 0.0]),
    ):

        ok = self.left_franka.Rmpflow_Move(target_position, target_orientation)
        if not ok and self.raise_on_rmp_failure:
            raise RMPFlowPlanningError("Left-arm RMPflow move failed")
        return ok

    def Rmpflow_Right_Move(
        self,
        target_position,
        target_orientation=np.array([180.0, 0.0, 180.0]),
    ):

        ok = self.right_franka.Rmpflow_Move(target_position, target_orientation)
        if not ok and self.raise_on_rmp_failure:
            raise RMPFlowPlanningError("Right-arm RMPflow move failed")
        return ok

    #     self,
    #     left_target_position,
    #     right_target_position,

    #     """

    #     """

    #     else:

    #     else:

    #         else:

    #         else:

    #             return 100

    #             return False

    #             return False

    #             return True

    def Rmpflow_Both_Move(
        self,
        left_target_position,
        right_target_position,
        left_target_orientation=None,
        right_target_orientation=None,
    ):

        cprint(
            f"left_target_position:{left_target_position},right_target_position:{right_target_position}",
            "white",
        )
        left_target_ee_position = left_target_position
        right_target_ee_position = right_target_position
        if left_target_orientation is not None:
            left_target_ee_orientation = euler_angles_to_quat(
                left_target_orientation, degrees=True
            )
        else:
            left_target_ee_orientation = None
        if right_target_orientation is not None:
            right_target_ee_orientation = euler_angles_to_quat(
                right_target_orientation, degrees=True
            )
        else:
            right_target_ee_orientation = None

        self.left_error_nochange_epoch = 0
        self.right_error_nochange_epoch = 0
        self.left_pre_error = 0.0
        self.right_pre_error = 0.0

        while True:
            left_pos, left_ori = self.left_franka.get_cur_ee_pos()
            left_gripper_pos = left_pos + Rotation(left_ori, np.array([0.0, 0.0, 0.1]))
            left_error = np.linalg.norm(left_target_position - left_gripper_pos)
            left_error_gap = abs(left_error - self.left_pre_error)
            self.left_pre_error = left_error
            if left_error_gap < 1e-4:
                self.left_error_nochange_epoch += 1

            right_pos, right_ori = self.right_franka.get_cur_ee_pos()
            right_gripper_pos = right_pos + Rotation(
                right_ori, np.array([0.0, 0.0, 0.1])
            )
            right_error = np.linalg.norm(right_target_position - right_gripper_pos)
            right_error_gap = abs(right_error - self.right_pre_error)
            self.right_pre_error = right_error
            if right_error_gap < 1e-4:
                self.right_error_nochange_epoch += 1

            #     return False
            if (
                self.left_error_nochange_epoch > 50
                and self.right_error_nochange_epoch > 50
            ):
                cprint("Both Frankas RMPflow Controller failed", "red")
                return 100

            elif self.left_error_nochange_epoch > 100 and right_error < 0.001:
                cprint("Only Right Franka RMPflow Controller succeeded", "yellow")
                return False

            elif self.right_error_nochange_epoch > 100 and left_error < 0.001:
                cprint("Only Left Franka RMPflow Controller succeeded", "yellow")
                return False

            elif left_error < 0.001 and right_error < 0.001:
                cprint("Both Frankas RMPflow Controller succeeded", "green")
                return True

            self.left_franka.Rmpflow_Step_Action(
                left_target_ee_position, left_target_ee_orientation
            )
            self.right_franka.Rmpflow_Step_Action(
                right_target_ee_position, right_target_ee_orientation
            )

    def get_left_gripper_pose(self):

        left_ee_pos, left_ee_ori = self.left_franka.get_cur_ee_pos()

        left_gripper_pos = left_ee_pos + Rotation(
            left_ee_ori, np.array([0.0, 0.0, 0.1])
        )
        return left_gripper_pos, left_ee_ori

    def get_right_gripper_pose(self):

        right_ee_pos, right_ee_ori = self.right_franka.get_cur_ee_pos()

        right_gripper_pos = right_ee_pos + Rotation(
            right_ee_ori, np.array([0.0, 0.0, 0.1])
        )
        return right_gripper_pos, right_ee_ori
