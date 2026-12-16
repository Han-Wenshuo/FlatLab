import isaacsim.core.utils.prims as prims_utils
from isaacsim.core.utils.prims import set_prim_visibility


def set_prim_visible_group(prim_path_list: list, visible: bool):
    """
    Set the visibility of a group of prims.

    Args:
        prim_path_list (list): List of prim paths to set visibility for.
        visible (bool): Visibility state to set.
    """
    for prim_path in prim_path_list:
        prim = prims_utils.get_prim_at_path(prim_path)
        set_prim_visibility(prim, visible)
