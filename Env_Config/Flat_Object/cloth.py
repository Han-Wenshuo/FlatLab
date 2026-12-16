import numpy as np

from pxr import UsdGeom
from isaacsim.core.api import World
from omni.physx.scripts import physicsUtils
from isaacsim.core.api.materials.particle_material import ParticleMaterial
from isaacsim.core.prims import (
    SingleXFormPrim,
    SingleClothPrim,
    SingleGeometryPrim,
    SingleParticleSystem,
)
from isaacsim.core.utils.prims import is_prim_path_valid
from isaacsim.core.utils.string import find_unique_string_name
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.rotations import euler_angles_to_quat


class ParticleSheet:
    def __init__(
        self,
        world: World,
        usd_path: str = None,
        pos: np.ndarray = np.array([0.0, 0.0, 0.5]),
        ori: np.ndarray = np.array([0.0, 0.0, 0.0]),
        scale: np.ndarray = np.array([0.0085, 0.0085, 0.0085]),
        visual_material_usd: str = None,
        particle_system_enabled: bool = True,
        enable_ccd: bool = True,
        solver_position_iteration_count: int = 16,
        global_self_collision_enabled: bool = True,
        non_particle_collision_enabled: bool = False,
        contact_offset: float = 0.010,  # important parameter
        rest_offset: float = 0.0075,  # important parameter
        particle_contact_offset: float = 0.010,  # important parameter
        fluid_rest_offset: float = 0.0075,
        solid_rest_offset: float = 0.0075,
        adhesion: float = 0.1,  # important parameter
        adhesion_offset_scale: float = 0.0,  # important parameter
        cohesion: float = 0.0,  # important parameter
        particle_adhesion_scale: float = 0.5,  # important parameter
        particle_friction_scale: float = 0.5,  # important parameter
        drag: float = 0.0,
        lift: float = 0.0,
        friction: float = 25.0,  # important parameter
        damping: float = 0.0,
        gravity_scale: float = 1.0,  # important parameter
        particle_mass: float = 1e-2,  # important parameter
        self_collision: bool = True,
        self_collision_filter: bool = True,
        stretch_stiffness: float = 1e12,  # 1e6
        bend_stiffness: float = 100.0,
        shear_stiffness: float = 100.0,
        spring_damping: float = 10.0,
        viscosity: float = 0.0,
        surface_tension: float = 0.0,
        name: str = "Fabric1",
        random_init: bool = False,
    ):
        if usd_path is None:
            raise ValueError("usd_path is required for ParticleSheet")
        self.world = world
        self.usd_path = usd_path
        self.position = pos
        self.scale = scale
        self.visual_material_usd = visual_material_usd
        self.stage = world.stage
        self.scene = world.get_physics_context()._physics_scene

        self.garment_view = UsdGeom.Xform.Define(self.stage, "/World/Garment")
        self.garment_name = find_unique_string_name(
            initial_name="garment",
            is_unique_fn=lambda x: not world.scene.object_exists(x),
        )
        self.garment_prim_path = find_unique_string_name(
            "/World/Garment/garment", is_unique_fn=lambda x: not is_prim_path_valid(x)
        )
        self.particle_system_path = find_unique_string_name(
            "/World/Garment/particleSystem",
            is_unique_fn=lambda x: not is_prim_path_valid(x),
        )
        self.particle_material_path = find_unique_string_name(
            "/World/Garment/particleMaterial",
            is_unique_fn=lambda x: not is_prim_path_valid(x),
        )
        if random_init:
            yaw_deg = int(np.random.randint(-10, 11))
            ori = np.array([0.0, 0.0, yaw_deg], dtype=float)
        self.orientation = ori
        self.my_position = pos
        self.my_orientation = ori

        self.name = name

        # define particle system for garment
        self.particle_system = SingleParticleSystem(
            prim_path=self.particle_system_path,
            simulation_owner=self.scene.GetPath(),
            particle_system_enabled=particle_system_enabled,
            enable_ccd=enable_ccd,
            solver_position_iteration_count=solver_position_iteration_count,
            global_self_collision_enabled=global_self_collision_enabled,
            non_particle_collision_enabled=non_particle_collision_enabled,
            contact_offset=contact_offset,
            rest_offset=rest_offset,  # 0.010
            particle_contact_offset=particle_contact_offset,  # 0.012
            fluid_rest_offset=fluid_rest_offset,
            solid_rest_offset=solid_rest_offset,
            wind=None,
            max_neighborhood=None,
            max_velocity=None,
        )

        # define particle material for garment
        self.particle_material = ParticleMaterial(
            prim_path=self.particle_material_path,
            adhesion=adhesion,  # 100.0
            adhesion_offset_scale=adhesion_offset_scale,
            cohesion=cohesion,  # 100.0
            particle_adhesion_scale=particle_adhesion_scale,  # 1.0
            particle_friction_scale=particle_friction_scale,  # 1.0
            drag=drag,
            lift=lift,
            friction=friction,  # 100.0
            damping=damping,  # 5.0
            gravity_scale=gravity_scale,
            viscosity=viscosity,
            vorticity_confinement=0.0,
            surface_tension=0.0,
        )

        # bind particle material to particle system
        physicsUtils.add_physics_material_to_prim(
            self.stage,
            self.stage.GetPrimAtPath(self.particle_system_path),
            self.particle_material_path,
        )

        # add garment usd to stage
        add_reference_to_stage(usd_path=self.usd_path, prim_path=self.garment_prim_path)

        # define garment Xform
        self.garment = SingleXFormPrim(
            prim_path=self.garment_prim_path,
            name=self.garment_name,
            position=self.position,
            orientation=euler_angles_to_quat(self.orientation, degrees=True),
            scale=self.scale,
        )

        # add particle cloth attribute to garment
        self.garment_mesh_prim_path = self.garment_prim_path + "/mesh"
        self.garment_mesh = SingleClothPrim(
            name=self.garment_name + "_mesh",
            prim_path=self.garment_mesh_prim_path,
            particle_system=self.particle_system,
            particle_material=self.particle_material,
            particle_mass=particle_mass,
            self_collision=self_collision,
            self_collision_filter=self_collision_filter,
            stretch_stiffness=stretch_stiffness,  # 1e6
            bend_stiffness=bend_stiffness,
            shear_stiffness=shear_stiffness,
            spring_damping=spring_damping,
        )
        # get particle controller
        self.particle_controller = self.garment_mesh._cloth_prim_view

    def set_world_poses(self, position, orientation):
        self.garment_mesh.set_world_pose(position, orientation)


class RigidSheet:
    def __init__(
        self,
        world,
        path,
        position=None,
        orientation=None,
        scale=np.array([0.7, 0.7, 0.7]),
    ):
        self.path = path
        self.prim_path = "/World/Garment"
        add_reference_to_stage(usd_path=path, prim_path=self.prim_path)

        if position is None:
            position = np.array([0, 0, 0])

        if orientation is None:
            orientation = euler_angles_to_quat([90.0, 0.0, 0.0], degrees=True)
        else:
            orientation = euler_angles_to_quat(orientation, degrees=True)

        orientation = [0.70711, 0.70711, 0.0, 0.0]
        self.rigid_form = SingleXFormPrim(
            prim_path=self.prim_path,
            name="garment",
            position=position,
            orientation=orientation,
            scale=scale,
        )
        self.geom_prim = SingleGeometryPrim(prim_path=self.prim_path, collision=True)
        self.geom_prim.set_collision_approximation("meshSimplification")

    def set_world_poses(self, position, orientation):
        self.rigid_form.set_world_pose(position=position, orientation=orientation)
