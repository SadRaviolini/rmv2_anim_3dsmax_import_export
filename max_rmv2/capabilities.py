"""Container- and version-driven UI capabilities and format migration helpers."""

from __future__ import annotations

from typing import Any

from tw_formats import arm_format as armf
from tw_formats import rmv2_format as rf

from . import metadata
from .max_backend import MaxSceneBackend

_ALL_RMV2_VERTEX_FORMATS: tuple[str, ...] = (
    "AUTO",
    "STATIC",
    "WEIGHTED",
    "CINEMATIC",
    "POSITION16",
    "POSITION_HALF",
    "POSITION_UV",
    "GRASS",
    "TREE_BILLBOARD",
    "VEGETATION",
    "SWAY",
    "COLLISION",
    "S2_POSITION_UV",
    "S2_STATIC",
    "S2_STATIC_FLOAT",
    "S2_BOW_WAVE",
    "S2_GRASS",
    "S2_TREE_V3",
    "S2_TREE_LEGACY",
    "S2_TREE_BILLBOARD",
)

_VMPF_VERTEX_FORMATS: tuple[str, ...] = (
    "AUTO",
    metadata.VMPF_SKINNED,
    metadata.VMPF_RIGID,
)

_ITEM_BY_KEY = {item[0]: item for item in metadata.VERTEX_FORMAT_ITEMS}


def collection_caps(container: str, version: int) -> set[str]:
    """Return capability keys active at the container/root level."""
    c = str(container or "RMV2").upper()
    v = int(version)
    if c == "RMV2":
        caps = {"lod_ladder", "lod_levels", "camera_distance", "auto_lods", "lod_overrides", "skeleton_name"}
        if v in rf.SHOGUN2_VERSIONS:
            caps.add("tree_collision")
        if v in (5, 6):
            caps.add("attila_tech_cs2")
        if v == 0:
            caps.discard("skeleton_name")
        if v >= 5:
            caps.add("attach_points")
        if v >= 7:
            caps.add("quality_level")
        return caps
    if c == "ARM":
        return {"skeleton_name"}
    if c == "RIGID":
        return set()
    if c == "WINDOWS":
        return set()
    if c == "VMPF":
        caps = {"lod_ladder", "lod_levels", "auto_lods", "lod_overrides", "skeleton_name", "shader_params", "has_attachment"}
        if v >= 3:
            caps.add("material_names")
        return caps
    if c == "VWM":
        caps = {"lod_levels", "skeleton_name"}
        if v >= 1:
            caps.add("shader_params")
        return caps
    return set()


def object_caps(container: str, version: int, is_attachment: bool = False) -> set[str]:
    """Return capability keys active at the per-mesh level."""
    c = str(container or "RMV2").upper()
    v = int(version)
    if c == "VWM" and is_attachment:
        c = "ARM"
        v = 5

    if c == "RMV2":
        caps = {
            "vertex_format",
            "material_id",
            "model_name",
            "alpha_mode",
            "shader_name",
            "render_flag",
            "textures",
            "texture_directory",
            "matrix_index",
            "parent_matrix_index",
            "filters",
        }
        if v in rf.SHOGUN2_VERSIONS:
            caps -= {"alpha_mode", "filters", "parent_matrix_index", "texture_directory"}
            if v < 2:
                caps.discard("shader_name")
        return caps
    if c == "ARM":
        caps = {"textures", "matrix_index"}
        if v >= armf._PARAMS_FROM_VERSION:
            caps.add("shader_params")
        return caps
    if c == "RIGID":
        caps = {"textures"}
        if v >= armf._PARAMS_FROM_VERSION:
            caps.add("shader_params")
        return caps
    if c == "WINDOWS":
        caps = {"model_name", "textures"}
        if v >= armf._PARAMS_FROM_VERSION:
            caps.add("shader_params")
        return caps
    if c == "VMPF":
        return {"vertex_format", "matrix_index", "material_names"}
    if c == "VWM":
        return {"matrix_index"}
    return set()


def max_arm_textures(version: int) -> int:
    """Number of texture slots supported by ARM / Rigid version."""
    slot_count, _ = armf.texture_layout(int(version))
    return int(slot_count)


def vertex_format_keys(container: str, version: int) -> tuple[str, ...]:
    """Valid vertex format keys for `(container, version)`."""
    del version
    c = str(container or "RMV2").upper()
    if c == "RMV2":
        return _ALL_RMV2_VERTEX_FORMATS
    if c == "VMPF":
        return _VMPF_VERTEX_FORMATS
    return ()


def vertex_format_items(container: str, version: int) -> list[tuple[str, str, str]]:
    """Dropdown items `(key, label, tooltip)` allowed for `(container, version)`."""
    return [
        _ITEM_BY_KEY[k]
        for k in vertex_format_keys(container, version)
        if k in _ITEM_BY_KEY
    ]


def convert_invalid_vertex_formats(
    backend: MaxSceneBackend,
    meshes: list[Any],
    container: str,
    version: int,
) -> list[str]:
    """Normalize any mesh whose `vertex_format` is invalid for `(container, version)`.

    Returns the names of nodes whose metadata was updated.
    """
    allowed = vertex_format_keys(container, version)
    if not allowed:
        return []
    allowed_set = set(allowed)
    c = str(container or "RMV2").upper()
    changed: list[str] = []

    for node in meshes:
        ms = metadata.read_mesh_settings(backend, node)
        cur = ms.vertex_format
        if cur in allowed_set:
            continue
        if c == "VMPF":
            new_fmt = (
                metadata.VMPF_SKINNED
                if backend.read_skin_weights(node) is not None
                else metadata.VMPF_RIGID
            )
        else:
            if cur == metadata.VMPF_RIGID:
                new_fmt = "STATIC"
            elif cur == metadata.VMPF_SKINNED:
                new_fmt = "WEIGHTED"
            else:
                new_fmt = allowed[0]

        if new_fmt != cur:
            ms.vertex_format = new_fmt
            metadata.write_mesh_settings(backend, node, ms)
            changed.append(backend.get_node_name(node))
    return changed
