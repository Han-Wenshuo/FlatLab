import numpy as np
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.prims import SingleRigidPrim, SingleGeometryPrim
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.core.api.materials.physics_material import PhysicsMaterial
from omni.physx.scripts import physicsUtils


class Rigid_Flat_Object:
    def __init__(
        self,
        world,
        name,
        path,
        position=np.array([0.15, 0.0, 0.8]),
        orientation=np.array([0, 0, 0]),
        scale=np.array([0.7, 0.7, 0.7]),
        random_init=False,
        type: int = 1,
    ):
        self.my_position = position
        self.my_orientation = orientation
        self.path = path
        self.name = name
        self.prim_path = "/World/Rigid_Flat_Object"
        add_reference_to_stage(usd_path=path, prim_path=self.prim_path)

        self.sample_type = type

        force_zero_ori = "Clock" in name

        if position is None:
            position = np.array([0, 0, 0])
        if orientation is None:
            orientation = euler_angles_to_quat([0.0, 0.0, 0.0], degrees=True)
        else:
            orientation = euler_angles_to_quat(orientation, degrees=True)

        self.rigid_form = SingleRigidPrim(
            self.prim_path,
            name="rigid_flat_object",
            position=position,
            orientation=orientation,
            scale=scale,
        )

        self.physics_material_path = "/World/Rigid_Flat_Object/PhysicsMaterial"
        self.world = world
        self.stage = world.stage

        self.physics_material = PhysicsMaterial(
            prim_path=self.physics_material_path,
            name="PhysicsMaterial",
            static_friction=2,
            dynamic_friction=1.8,
        )

        self.geom_prim = SingleGeometryPrim(prim_path=self.prim_path, collision=True)

        self.geom_prim.set_collision_approximation("meshSimplification")

    def set_world_poses(self, position, orientation):
        """
        Args:
            positions: list of [x, y, z]
            orientations: list of [qx, qy, qz, qw]
        """
        self.rigid_form.set_world_pose(position=position, orientation=orientation)

    def set_mass(self, mass):
        self.rigid_form.set_mass(mass)

    def get_mass(self):
        return self.rigid_form.get_mass()


class Rigid:
    def __init__(
        self,
        world,
        path,
        position=None,
        orientation=None,
        scale=np.array([0.7, 0.7, 0.7]),
    ):
        self.path = path
        self.prim_path = "/World/Rigid"
        add_reference_to_stage(usd_path=path, prim_path=self.prim_path)
        if position is None:
            position = np.array([0, 0, 0])

        if orientation is None:
            orientation = euler_angles_to_quat(
                [90.0, 0.0, 0.0], degrees=True, extrinsic=False
            )
        else:
            orientation = euler_angles_to_quat(
                orientation, degrees=True, extrinsic=False
            )

        self.rigid_form = SingleRigidPrim(
            self.prim_path,
            name="rigid",
            position=position,
            orientation=orientation,
            scale=scale,
        )

        self.physics_material_path = "/World/Rigid/PhysicsMaterial"
        self.world = world
        self.stage = world.stage

        self.physics_material = PhysicsMaterial(
            prim_path=self.physics_material_path,
            name="PhysicsMaterial",
            static_friction=0.4,
            dynamic_friction=0.35,
        )

        physicsUtils.add_physics_material_to_prim(
            self.stage,
            self.stage.GetPrimAtPath("/World/Rigid"),
            self.physics_material_path,
        )
        self.geom_prim = SingleGeometryPrim(prim_path=self.prim_path, collision=True)
        self.geom_prim.set_collision_approximation("meshSimplification")

    def set_world_poses(self, position, orientation):
        """
        Args:
            positions: list of [x, y, z]
            orientations: list of [qx, qy, qz, qw]
        """
        self.rigid_form.set_world_pose(position=position, orientation=orientation)

    def set_mass(self, mass):
        self.rigid_form.set_mass(mass)

    def get_mass(self):
        return self.rigid_form.get_mass()
