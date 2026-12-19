"""Exporter: 3ds Max scene -> .animatable_rigid_model & .rigid_model (v0-v5)."""

from __future__ import annotations

from typing import Any

import numpy as np

from tw_formats import arm_format as armf
from tw_formats import rmv2_format as rf

from . import export_rmv2, math3d, metadata, skeleton
from .max_backend import MaxSceneBackend, get_default_backend


class ArmExportError(Exception):
    """Raised when scene objects cannot be exported to ARM / Rigid Model."""


def _arm_textures_from_settings(
    settings: metadata.MeshSettings,
    version: int,
    warnings: list[str],
    obj_name: str,
) -> list[str]:
    by_id = {slot.type_as_int(): slot.path for slot in settings.textures}
    slots = [
        by_id.get(rf.TEXTURE_TYPE_DIFFUSE, ""),
        by_id.get(rf.TEXTURE_TYPE_NORMAL, ""),
        by_id.get(12, by_id.get(11, "")),
        by_id.get(rf.TEXTURE_TYPE_AMBIENT_OCCLUSION, ""),
    ]
    if not any(slots) and settings.textures:
        for i, slot in enumerate(settings.textures[:4]):
            slots[i] = slot.path

    limit, _ = armf.texture_layout(version)
    dropped = [name for name in slots[limit:] if name]
    if dropped:
        warnings.append(
            f"{obj_name}: ARM v{version} supports {limit} texture slot(s); "
            f"ignoring trailing texture(s): {', '.join(dropped)}"
        )
    for i in range(limit, 4):
        slots[i] = ""
    return slots


def build_arm_mesh(
    backend: MaxSceneBackend,
    obj: Any,
    version: int,
    scale: float,
    *,
    is_rigid: bool = False,
    bone_index: int | None = None,
    use_bone_world: bool = True,
    reference_skeleton: Any | None = None,
    warnings: list[str] | None = None,
) -> armf.ArmMesh | None:
    """Build one `ArmMesh` from a 3ds Max mesh node."""
    warn_list = warnings if warnings is not None else []
    obj_name = backend.get_node_name(obj)
    settings = metadata.read_mesh_settings(backend, obj)
    extra = export_rmv2._extra_data(settings)

    resolved_bone: int | None = bone_index
    if resolved_bone is None and not is_rigid:
        idx = skeleton.resolve_matrix_index(backend, obj, settings)
        resolved_bone = max(0, idx)

    ref_bone = None
    if (
        not is_rigid
        and use_bone_world
        and resolved_bone is not None
        and not skeleton.is_rigid_bone_parented(backend, obj)
    ):
        skel = reference_skeleton or skeleton.find_context_skeleton(backend)
        if skel is not None:
            ref_bone = skeleton.bone_nodes_by_index(backend, skel).get(int(resolved_bone))

    extracted = export_rmv2.extract_mesh_arrays(
        backend,
        obj,
        scale,
        apply_modifiers=True,
        bone_local_space=(not is_rigid and use_bone_world),
        include_world_translation=True,
        reference_bone_node=ref_bone,
        warnings=warn_list,
    )
    if extracted is None:
        return None

    # Unpainted 3ds Max meshes have no colour channel; default to opaque white
    # rather than extract_mesh_arrays' black (0,0,0,1) so shaders multiplying
    # diffuse by vertex colour do not darken the exported model.
    weld_colours = (
        extracted["colours"]
        if extracted.get("has_colours", True)
        else np.ones((int(extracted["nl"]), 4), dtype=np.float32)
    )

    welded = export_rmv2.weld_loops(
        extracted["loop_vidx"],
        extracted["tri_loops"],
        extracted["normals_g"],
        extracted["tangents_g"],
        extracted["binormals_g"],
        extracted["uv0_g"],
        extracted["uv1_g"],
        weld_colours,
        extracted["mirrored"],
        quantize_half_uv=False,
        max_vertices=None,
        obj_name=obj_name,
    )
    src_vidx = welded["src_vidx"]
    positions = extracted["positions_game"][src_vidx].astype(np.float32)

    textures = _arm_textures_from_settings(settings, version, warn_list, obj_name)
    raw_flags = extra.get("arm_texture_flags", [0, 0, 0])
    tex_flags = [int(raw_flags[i]) if i < len(raw_flags) else 0 for i in range(3)]

    if version >= armf._PARAMS_FROM_VERSION:
        if settings.shader_params_initialized or settings.shader_params:
            float_params, vec4_params = metadata.params_to_tw(settings.shader_params)
        else:
            float_params, vec4_params = armf.default_params()
    else:
        float_params, vec4_params = [], []

    return armf.ArmMesh(
        version=int(version),
        textures=textures,
        texture_flags=tex_flags,
        float_params=float_params,
        vec4_params=vec4_params,
        bone_index=(None if is_rigid else int(resolved_bone or 0)),
        positions=positions,
        normals=welded["normals"],
        uv0=welded["uv0"],
        uv1=welded["uv1"],
        tangents=welded["tangents"],
        binormals=welded["binormals"],
        colours=armf.rgba_to_argb(welded["colours"]),
        indices=welded["tris"].ravel().astype(np.uint32),
    )


def build_arm_file(
    backend: MaxSceneBackend,
    root: Any | None,
    objs: list[Any],
    options: dict[str, Any],
    warnings: list[str],
    *,
    is_rigid: bool = False,
) -> tuple[armf.ArmFile, dict[str, Any]]:
    """Build an `ArmFile` (`.animatable_rigid_model` or `.rigid_model`) from `objs`."""
    rs = metadata.read_root_settings(backend, root) if root is not None else None
    default_ver = rs.arm_version if rs is not None else 5
    raw_ver = options.get("version")
    version = int(default_ver if raw_ver is None else raw_ver)
    if version not in metadata.ARM_VERSIONS:
        raise ArmExportError(
            f"Unsupported ARM / Rigid Model version {version} (supported: {metadata.ARM_VERSIONS})."
        )

    scale = math3d.resolve_export_scale(
        backend,
        float(options.get("global_scale", 1.0)),
        bool(options.get("auto_unit_scale", True)),
    )
    use_bone_world = bool(options.get("use_bone_world", True))
    skel = (
        skeleton.find_skeleton_under_root(backend, root)
        if root is not None
        else skeleton.find_context_skeleton(backend)
    )

    meshes: list[armf.ArmMesh] = []
    for obj in objs:
        arm_mesh = build_arm_mesh(
            backend,
            obj,
            version,
            scale,
            is_rigid=is_rigid,
            use_bone_world=use_bone_world,
            reference_skeleton=skel,
            warnings=warnings,
        )
        if arm_mesh is not None:
            meshes.append(arm_mesh)

    if not meshes:
        raise ArmExportError("No exportable mesh geometry found")

    arm = armf.ArmFile(meshes=meshes)
    if is_rigid:
        if options.get("use_custom_bbox") and options.get("custom_bbox"):
            bbox = tuple(float(v) for v in options["custom_bbox"][:6])
            if len(bbox) == 6:
                arm.bounding_box = bbox
        if arm.bounding_box is None:
            arm.bounding_box = arm.computed_bounding_box()

    stats = {
        "meshes": len(meshes),
        "vertices": sum(m.vertex_count for m in meshes),
        "triangles": sum(len(m.indices) // 3 for m in meshes),
        "version": int(version),
    }
    return arm, stats


def export_file(
    backend: MaxSceneBackend | None,
    filepath: str,
    options: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Export scene root / selection to `.animatable_rigid_model` or `.rigid_model`."""
    if backend is None:
        backend = get_default_backend()
    opts = dict(options or {})
    warnings: list[str] = []

    root, lods = export_rmv2.gather_lods(backend, opts)
    objs = [o for _, grp in lods[:1] for o in grp]
    if not objs:
        objs = [o for _, grp in lods for o in grp]
    if not objs:
        raise ArmExportError("Nothing to export: no mesh objects selected or found in root")

    rs = metadata.read_root_settings(backend, root) if root is not None else None
    if "rigid_model" in opts:
        is_rigid = bool(opts["rigid_model"])
    elif filepath.lower().endswith(".rigid_model"):
        is_rigid = True
    elif filepath.lower().endswith(".animatable_rigid_model"):
        is_rigid = False
    else:
        is_rigid = bool(rs is not None and rs.container == "RIGID")

    arm, stats = build_arm_file(backend, root, objs, opts, warnings, is_rigid=is_rigid)
    blob = armf.save(arm)
    with open(filepath, "wb") as handle:
        handle.write(blob)

    stats["bytes"] = len(blob)
    stats["rigid_model"] = is_rigid
    return stats, warnings
