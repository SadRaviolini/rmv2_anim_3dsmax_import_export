"""Importer: .animatable_rigid_model & .rigid_model (v0-v5) -> 3ds Max scene."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from tw_formats import arm_format as armf
from tw_formats import rmv2_format as rf
from tw_formats import utils

from . import materials as rmv2_materials
from . import math3d, mesh_build, metadata, scene_layout, skeleton
from .max_backend import MaxSceneBackend, get_default_backend

ARM_TEXTURE_SLOT_IDS: tuple[int, ...] = (
    rf.TEXTURE_TYPE_DIFFUSE,
    rf.TEXTURE_TYPE_NORMAL,
    12,  # Gloss
    rf.TEXTURE_TYPE_AMBIENT_OCCLUSION,
)


class ArmImportError(Exception):
    """Raised when an ARM / Rigid Model file cannot be imported."""


def build_arm_mesh_node(
    backend: MaxSceneBackend,
    arm_mesh: armf.ArmMesh,
    *,
    name: str,
    scale: float,
    parent: Any | None,
    layer_name: str | None,
    container: str = "ARM",
    is_first: bool = False,
    bounding_box: tuple[float, ...] | None = None,
    options: dict[str, Any] | None = None,
    bone_nodes: dict[int, Any] | None = None,
) -> Any:
    """Create a 3ds Max Editable_Mesh (or Editable_Poly) for one decoded `ArmMesh`."""
    opts = dict(options or {})
    n = int(arm_mesh.vertex_count)
    tris = np.asarray(arm_mesh.indices, dtype=np.int64)
    usable = (len(tris) // 3) * 3
    tris = tris[:usable].reshape(-1, 3)

    if n > 0 and len(tris) and int(tris.max()) >= n:
        raise ArmImportError(
            f"{name}: index {int(tris.max())} out of range for {n} vertices"
        )

    pos_max = math3d.game_to_max_points(arm_mesh.positions) * float(scale)
    tris_max = utils.reverse_winding(tris)
    uv0 = utils.flip_uv_v(arm_mesh.uv0) if n > 0 else None
    uv1 = utils.flip_uv_v(arm_mesh.uv1) if n > 0 and arm_mesh.version >= 3 else None
    colours = (
        np.clip(arm_mesh.colours, 0.0, 1.0)
        if n > 0 and arm_mesh.version >= 1
        else None
    )
    normals = mesh_build.prepare_max_normals(arm_mesh.normals) if n > 0 else None

    world_mat4 = np.eye(4, dtype=np.float64)
    node = backend.create_mesh_node(
        name=name,
        positions=pos_max,
        tris=tris_max,
        uv0=uv0,
        uv1=uv1,
        colours=colours,
        normals=normals,
        import_as_editable_poly=bool(opts.get("import_as_editable_poly", False)),
        world_mat4=world_mat4,
        parent=parent,
    )
    if layer_name:
        backend.add_node_to_layer(layer_name, node)

    textures = [
        metadata.TextureSlot.from_int(
            ARM_TEXTURE_SLOT_IDS[i],
            arm_mesh.textures[i] if i < len(arm_mesh.textures) else "",
        )
        for i in range(len(ARM_TEXTURE_SLOT_IDS))
    ]
    extra: dict[str, Any] = {
        "arm_version": int(arm_mesh.version),
        "arm_texture_flags": [int(f) for f in arm_mesh.texture_flags],
    }
    if is_first and bounding_box is not None:
        extra["arm_has_bbox"] = True
        extra["arm_bbox"] = [float(v) for v in bounding_box]

    settings = metadata.MeshSettings(
        model_name=name[:31],
        vertex_format="AUTO",
        material_id="AUTO",
        alpha_mode="NONE",
        render_flag=0,
        shader_name="",
        matrix_index=int(arm_mesh.bone_index) if arm_mesh.bone_index is not None else -1,
        parent_matrix_index=-1,
        textures=textures,
        textures_initialized=True,
        shader_params=metadata.params_from_tw(arm_mesh.float_params, arm_mesh.vec4_params),
        shader_params_initialized=True,
        assigned_lod_name=layer_name or "",
        extra_json=json.dumps(extra),
    )
    metadata.write_mesh_settings(backend, node, settings)

    if (
        arm_mesh.bone_index is not None
        and bone_nodes
        and int(arm_mesh.bone_index) in bone_nodes
    ):
        skeleton.attach_rigid_to_bone(backend, node, bone_nodes[int(arm_mesh.bone_index)])

    if opts.get("build_materials", True):
        mat_textures = [(slot.type_as_int(), slot.path) for slot in textures if slot.path]
        pbr = rmv2_materials.build_material(
            backend=backend,
            name=name,
            textures=mat_textures,
            alpha_mode="OPAQUE",
            texture_root=str(opts.get("texture_root", "")),
        )
        backend.assign_material(node, pbr)

    return node


def import_arm_file(
    backend: MaxSceneBackend | None,
    arm: armf.ArmFile,
    stem: str,
    options: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
    *,
    is_rigid: bool | None = None,
) -> tuple[Any, dict[str, Any], list[str]]:
    """Import an already-decoded `ArmFile` into 3ds Max. Returns `(root_node, stats, warnings)`."""
    if backend is None:
        backend = get_default_backend()
    opts = dict(options or {})
    warn_list = warnings if warnings is not None else []
    create_helpers = bool(opts.get("create_helpers", True))

    if is_rigid is None:
        is_rigid = arm.bounding_box is not None or (
            bool(arm.meshes) and all(m.bone_index is None for m in arm.meshes)
        )
    container = "RIGID" if is_rigid else "ARM"

    scale = math3d.resolve_import_scale(
        backend,
        float(opts.get("global_scale", 1.0)),
        bool(opts.get("auto_unit_scale", True)),
    )

    created_nodes: list[Any] = []
    with backend.undo_block(f"Import Total War {container} ({stem})"):
        skel_root = None
        if not is_rigid and opts.get("attach_skeleton", True):
            skel_root = skeleton.find_context_skeleton(backend)

        if create_helpers:
            root = scene_layout.new_root(backend, stem, version=8, scale=scale)
            rs = metadata.read_root_settings(backend, root) or metadata.RootSettings()
            rs.container = container
            rs.arm_version = int(arm.version)
            if skel_root is not None:
                scene_layout.adopt_skeleton(backend, root, skel_root)
                ss = metadata.read_skeleton_settings(backend, skel_root)
                if ss is not None and ss.skeleton_name:
                    rs.skeleton_name = ss.skeleton_name
            metadata.write_root_settings(backend, root, rs)

            lod_name: str | None = f"{stem}_lod0"
            lod_node = scene_layout.new_lod(backend, root, lod_name, level=0, scale=scale)
        else:
            root = None
            lod_name = None
            lod_node = None

        bone_nodes = (
            skeleton.bone_nodes_by_index(backend, skel_root)
            if skel_root is not None
            else {}
        )

        total_verts = 0
        total_tris = 0
        for idx, arm_mesh in enumerate(arm.meshes):
            part_name = f"{stem}_{idx}"
            node = build_arm_mesh_node(
                backend,
                arm_mesh,
                name=part_name,
                scale=scale,
                parent=lod_node,
                layer_name=lod_name,
                container=container,
                is_first=(idx == 0),
                bounding_box=arm.bounding_box,
                options=opts,
                bone_nodes=bone_nodes,
            )
            created_nodes.append(node)
            total_verts += int(arm_mesh.vertex_count)
            total_tris += len(arm_mesh.indices) // 3

    stats = {
        "meshes": len(arm.meshes),
        "vertices": total_verts,
        "triangles": total_tris,
        "version": int(arm.version),
        "container": container,
        "nodes": created_nodes,
    }
    return root, stats, warn_list


def import_file(
    backend: MaxSceneBackend | None,
    filepath: str,
    options: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any], list[str]]:
    """Import `.animatable_rigid_model` or `.rigid_model` into 3ds Max."""
    if backend is None:
        backend = get_default_backend()
    opts = dict(options or {})
    warnings: list[str] = []

    with open(filepath, "rb") as handle:
        data = handle.read()
    try:
        arm = armf.load(data, allow_trailing=False)
    except armf.ArmFormatError as exc:
        raise ArmImportError(str(exc)) from exc

    stem = os.path.splitext(os.path.basename(filepath))[0]
    ext = os.path.splitext(filepath)[1].lower()
    is_rigid: bool | None = True if ext == ".rigid_model" else None
    return import_arm_file(backend, arm, stem, opts, warnings, is_rigid=is_rigid)
