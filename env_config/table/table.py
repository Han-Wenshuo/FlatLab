import numpy as np
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.prims import SingleXFormPrim, SingleGeometryPrim
from isaacsim.core.utils.rotations import euler_angles_to_quat

from omni.physx.scripts import physicsUtils
from isaacsim.core.api.materials.physics_material import PhysicsMaterial


class Table:
    def __init__(
        self,
        world,
        path,
        position=None,
        orientation=None,
        scale=np.array([0.7, 0.7, 0.7]),
        static_friction=0.6,
        dynamic_friction=0.5,
        restitution=0.05,
    ):
        self.path = path
        self.prim_path = "/World/Table"
        add_reference_to_stage(usd_path=path, prim_path=self.prim_path)

        if position is None:
            position = np.array([0, 0, 0])
        if orientation is None:
            orientation = euler_angles_to_quat([90.0, 0.0, 0.0], degrees=True)
        else:
            orientation = euler_angles_to_quat(orientation, degrees=True)

        self.rigid_form = SingleXFormPrim(
            prim_path=self.prim_path,
            name="table",
            position=position,
            orientation=orientation,
            scale=scale,
        )

        self.geom_prim = SingleGeometryPrim(prim_path=self.prim_path, collision=True)
        self.geom_prim.set_collision_approximation("meshSimplification")

        self.physics_material_path = "/World/Table/PhysicsMaterial"
        self.world = world
        self.stage = world.stage
        self.physics_material = PhysicsMaterial(
            prim_path=self.physics_material_path,
            name="PhysicsMaterial",
            static_friction=0.2,
            dynamic_friction=0.1,
        )
        physicsUtils.add_physics_material_to_prim(
            self.stage,
            self.stage.GetPrimAtPath("/World/Table"),
            self.physics_material_path,
        )
