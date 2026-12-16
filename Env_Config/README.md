# Simulation environment configuration

This directory follows the component-oriented layout used by DexGarmentLab.
It contains reusable Isaac Sim 4.5.0 wrappers for cameras, flat objects,
deformable objects, Franka robots, rooms, tables, and shared geometry/contact
utilities.

All repository-owned assets are resolved through `Env_Config.paths`. By
default, paths are relative to `assets/`; an external asset directory can be
selected with:

```bash
export FLATLAB_ASSETS=/path/to/flatlab-assets
```

Import these modules only after starting Isaac Sim, because `isaacsim`, `omni`
and `pxr` are supplied by the Isaac Sim Python runtime.
