"""Importer: .anim (v0, v1, v4-v8) -> 3ds Max bone hierarchy and animation keys."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from tw_formats import anim_format as af

from . import math3d, mesh_build, metadata, scene_layout, skeleton
from .max_backend import MaxSceneBackend, get_default_backend

DEFAULT_BONE_LENGTH = 0.1


class AnimImportError(Exception):
    """Raised when a .anim file cannot be imported."""


def _local_matrix(translation: Any, rotation_xyzw: Any, scale: float) -> np.ndarray:
    t_max = np.array(math3d.game_to_max_v(translation), dtype=np.float64) * float(scale)
    q_max = math3d.game_quat_xyzw_to_max_wxyz(rotation_xyzw)
    return math3d.compose_mat4(q_max, t_max)


def _unique_bone_names(bones: list[af.AnimBone]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for i, bone in enumerate(bones):
        name = bone.name or skeleton.fallback_bone_name(i)
        if name in seen:
            base = name
            n = 1
            while name in seen:
                name = f"{base}.{n:03d}"
                n += 1
        seen.add(name)
        names.append(name)
    return names


def _is_static(resolved: af.ResolvedAnim) -> bool:
    return bool(
        np.allclose(resolved.translations, resolved.translations[:1])
        and np.allclose(resolved.rotations, resolved.rotations[:1])
    )


def _looks_like_bindpose(resolved: af.ResolvedAnim) -> bool:
    num_frames = len(resolved.translations)
    return 1 <= num_frames <= 3 and _is_static(resolved)


def _find_target(
    backend: MaxSceneBackend,
) -> tuple[Any | None, list[Any], Any | None]:
    """Resolve `(root_node, meshes, skeleton_root)` from current selection."""
    sel = backend.get_selection()
    skel = skeleton.find_context_skeleton(backend)
    roots: list[Any] = []
    seen_roots: set[int] = set()
    meshes: list[Any] = []
    seen_meshes: set[int] = set()

    for node in sel:
        root = scene_layout.find_root_of(backend, node)
        if root is not None:
            h = backend.get_node_handle(root)
            if h not in seen_roots:
                seen_roots.add(h)
                roots.append(root)
        elif backend.is_mesh_node(node):
            h = backend.get_node_handle(node)
            if h not in seen_meshes:
                seen_meshes.add(h)
                meshes.append(node)

    for root in roots:
        for m in scene_layout.mesh_nodes_under_root(backend, root):
            h = backend.get_node_handle(m)
            if h not in seen_meshes:
                seen_meshes.add(h)
                meshes.append(m)

    root = roots[0] if roots else None
    if skel is None and root is not None:
        skel = skeleton.find_skeleton_under_root(backend, root, include_cloth=False)
    return root, meshes, skel


def _existing_skeleton_for_target(
    backend: MaxSceneBackend,
    root: Any | None,
    meshes: list[Any],
) -> Any | None:
    if root is not None:
        skel = skeleton.find_skeleton_under_root(backend, root, include_cloth=False)
        if skel is not None:
            return skel
    for m in meshes:
        skin_data = backend.read_skin_weights(m)
        if skin_data is not None:
            for bn in skin_data[0]:
                skel = skeleton.find_skeleton_root_for_bone(backend, bn)
                if skel is not None and not skeleton.is_cloth_skeleton(backend, skel):
                    return skel
        parent = backend.get_node_parent(m)
        if parent is not None and (
            backend.is_bone_node(parent) or metadata.read_node_kind(backend, parent) == "BONE"
        ):
            skel = skeleton.find_skeleton_root_for_bone(backend, parent)
            if skel is not None and not skeleton.is_cloth_skeleton(backend, skel):
                return skel
    return None


def _compute_world_matrices(
    bones: list[af.AnimBone],
    translations: np.ndarray,
    rotations: np.ndarray,
    scale: float,
) -> list[np.ndarray]:
    world: list[np.ndarray | None] = [None] * len(bones)

    def _eval(i: int) -> np.ndarray:
        if world[i] is None:
            local = _local_matrix(translations[i], rotations[i], scale)
            parent = bones[i].parent
            if 0 <= parent < len(bones) and parent != i:
                world[i] = _eval(parent) @ local
            else:
                world[i] = local
        return world[i]  # type: ignore[return-value]

    return [_eval(i) for i in range(len(bones))]


def build_skeleton(
    backend: MaxSceneBackend,
    anim: af.AnimFile,
    resolved: af.ResolvedAnim,
    name: str,
    scale: float,
    warnings: list[str],
    parent_root: Any | None = None,
) -> Any:
    """Build a 3ds Max bone hierarchy at frame 0 rest pose under a Skeleton Dummy."""
    bones = anim.bones
    bone_names = _unique_bone_names(bones)
    world = _compute_world_matrices(
        bones, resolved.translations[0], resolved.rotations[0], scale
    )

    missing = [
        bone_names[i]
        for i in range(len(bones))
        if not (resolved.has_translation[i] or resolved.has_rotation[i])
    ]
    if missing:
        warnings.append(
            f"{len(missing)} bone(s) have no data in this file (e.g. "
            f"{', '.join(missing[:4])}); import the skeleton .anim for a complete bind pose"
        )

    children_of: list[list[int]] = [[] for _ in bones]
    for i, bone in enumerate(bones):
        if 0 <= bone.parent < len(bones) and bone.parent != i:
            children_of[bone.parent].append(i)

    lengths: list[float] = [DEFAULT_BONE_LENGTH * scale] * len(bones)
    heads = [m[:3, 3] for m in world]
    for i, kids in enumerate(children_of):
        if kids:
            dists = [float(np.linalg.norm(heads[c] - heads[i])) for c in kids]
            max_d = max(dists)
            if max_d > 1e-4 * scale:
                lengths[i] = max_d
    for i, bone in enumerate(bones):
        if not children_of[i] and 0 <= bone.parent < len(bones) and bone.parent != i:
            lengths[i] = max(lengths[bone.parent] * 0.55, 1e-3 * scale)

    layer_name = backend.get_node_name(parent_root) if parent_root is not None else name
    backend.ensure_layer(layer_name, visible=True)

    skel_root = backend.create_dummy(name=name, parent=parent_root, size=0.1 * scale)
    backend.add_node_to_layer(layer_name, skel_root)
    skel_world = backend.get_node_transform_mat4(skel_root)
    world = [skel_world @ m for m in world]

    # Create bones parent-before-child via topological recursion
    created: list[Any | None] = [None] * len(bones)

    def _create(i: int) -> Any:
        if created[i] is not None:
            return created[i]
        parent_idx = bones[i].parent
        parent_node = (
            _create(parent_idx)
            if 0 <= parent_idx < len(bones) and parent_idx != i
            else skel_root
        )
        bnode = backend.create_bone(
            name=bone_names[i],
            world_mat4=world[i],
            length=lengths[i],
            parent=parent_node,
        )
        backend.configure_linear_controllers(bnode)
        backend.add_node_to_layer(layer_name, bnode)
        metadata.write_bone_metadata(
            backend,
            bnode,
            metadata.BoneMetadata(bone_index=i, original_name=bones[i].name),
        )
        created[i] = bnode
        return bnode

    for i in range(len(bones)):
        _create(i)

    return skel_root


def _store_metadata(backend: MaxSceneBackend, skel_root: Any, anim: af.AnimFile) -> None:
    prev = metadata.read_skeleton_settings(backend, skel_root)
    skel_name = anim.skeleton_name or (prev.skeleton_name if prev else "")
    settings = metadata.SkeletonSettings(
        is_rmv2_skeleton=True,
        is_cloth_skeleton=False,
        skeleton_name=skel_name,
        anim_version=int(anim.version),
        anim_fps=float(anim.frame_rate),
        anim_header_type=int(anim.header_type),
        flags=", ".join(anim.flags),
        has_event_block=bool(anim.has_event_block),
        extra_event_blocks_json=(
            json.dumps([[list(e) for e in block] for block in anim.extra_event_blocks])
            if anim.extra_event_blocks
            else ""
        ),
        events_json=(
            json.dumps([list(e) for e in anim.events]) if anim.events else ""
        ),
    )
    metadata.write_skeleton_settings(backend, skel_root, settings)


def apply_animation(
    backend: MaxSceneBackend,
    skel_root: Any,
    anim: af.AnimFile,
    resolved: af.ResolvedAnim,
    scale: float,
    warnings: list[str],
) -> int:
    """Key resolved animation frames onto `skel_root`'s bones. Returns keyed bone count."""
    bones = anim.bones
    num_frames = len(resolved.translations)
    pairs = skeleton.bone_index_pairs(backend, skel_root)

    by_index = {idx: bn for idx, bn in pairs}
    by_name = {backend.get_node_name(bn): bn for _, bn in pairs}

    index_to_node: dict[int, Any] = {}
    unmatched: list[str] = []
    for i, ab in enumerate(bones):
        bn = None
        # Prefer explicit stamped bone index when name collisions exist
        if i in by_index:
            meta = metadata.read_bone_metadata(backend, by_index[i])
            if meta is not None:
                bn = by_index[i]
        if bn is None:
            bn = by_name.get(ab.name or skeleton.fallback_bone_name(i))
        if bn is None:
            bn = by_name.get(skeleton.fallback_bone_name(i))
        if bn is None:
            unmatched.append(ab.name or skeleton.fallback_bone_name(i))
        else:
            index_to_node[i] = bn

    if unmatched:
        warnings.append(
            f"{len(unmatched)} bone(s) in .anim have no match on skeleton "
            f"'{backend.get_node_name(skel_root)}' (e.g. {', '.join(unmatched[:4])})"
        )
    if not index_to_node:
        raise AnimImportError(
            f"No bone of skeleton '{backend.get_node_name(skel_root)}' matches the file "
            f"(skeleton '{anim.skeleton_name}'). Wrong skeleton selected?"
        )

    # Read each bone's rest local matrix for any un-animated channels
    skel_world = backend.get_node_transform_mat4(skel_root)
    inv_skel_world = np.linalg.inv(skel_world)
    rest_world: dict[int, np.ndarray] = {}
    for i, bn in index_to_node.items():
        rest_world[i] = backend.get_node_transform_mat4(bn)
    rest_local: dict[int, np.ndarray] = {}
    for i, bn in index_to_node.items():
        parent_idx = bones[i].parent
        if 0 <= parent_idx < len(bones) and parent_idx in rest_world:
            rest_local[i] = np.linalg.inv(rest_world[parent_idx]) @ rest_world[i]
        else:
            parent_node = backend.get_node_parent(bn)
            if parent_node is not None and parent_node is not skel_root:
                rest_local[i] = (
                    np.linalg.inv(backend.get_node_transform_mat4(parent_node))
                    @ rest_world[i]
                )
            elif parent_node is skel_root:
                rest_local[i] = inv_skel_world @ rest_world[i]
            else:
                rest_local[i] = rest_world[i]

    # Topological parent-before-child ordering
    ordered_indices: list[int] = []
    visited: set[int] = set()

    def _visit(i: int) -> None:
        if i in visited or i not in index_to_node:
            return
        p = bones[i].parent
        if 0 <= p < len(bones) and p != i and p in index_to_node:
            _visit(p)
        visited.add(i)
        ordered_indices.append(i)

    for i in sorted(index_to_node):
        _visit(i)

    bones_ordered = [index_to_node[i] for i in ordered_indices]
    for bn in bones_ordered:
        backend.configure_linear_controllers(bn)

    world_by_frame: dict[int, list[np.ndarray]] = {}
    for f in range(num_frames):
        frame_world: dict[int, np.ndarray] = {}
        frame_list: list[np.ndarray] = []
        for i in ordered_indices:
            has_t = bool(resolved.has_translation[i])
            has_r = bool(resolved.has_rotation[i])
            t_vec, q_wxyz, _ = math3d.decompose_mat4(rest_local[i])
            if has_t:
                t_vec = (
                    np.array(math3d.game_to_max_v(resolved.translations[f][i]), dtype=np.float64)
                    * scale
                )
            if has_r:
                q_wxyz = math3d.game_quat_xyzw_to_max_wxyz(resolved.rotations[f][i])
            local_m4 = math3d.compose_mat4(q_wxyz, t_vec)

            p = bones[i].parent
            if 0 <= p < len(bones) and p in frame_world:
                w4 = frame_world[p] @ local_m4
            else:
                parent_node = backend.get_node_parent(index_to_node[i])
                if parent_node is not None and parent_node is not skel_root:
                    w4 = backend.get_node_transform_mat4(parent_node) @ local_m4
                else:
                    w4 = skel_world @ local_m4
            frame_world[i] = w4
            frame_list.append(w4)
        world_by_frame[f] = frame_list

    backend.key_bone_world_transforms(bones_ordered, world_by_frame)
    if anim.frame_rate > 0:
        backend.set_frame_rate(float(anim.frame_rate))
    backend.set_animation_range(0, max(0, num_frames - 1))
    backend.set_current_frame(0)

    keyed = sum(
        1
        for i in ordered_indices
        if resolved.has_translation[i] or resolved.has_rotation[i]
    )
    return keyed


def attach_meshes_to_skeleton(
    backend: MaxSceneBackend,
    meshes: list[Any],
    skel_root: Any,
    warnings: list[str],
) -> tuple[int, int]:
    """Attach meshes (rigid `matrix_index` or pending-weights `Skin`) to `skel_root`."""
    bone_by_idx = skeleton.bone_nodes_by_index(backend, skel_root)
    attached = 0
    skinned = 0
    for node in meshes:
        if skeleton.bound_to_cloth_skeleton(backend, node):
            continue
        settings = metadata.read_mesh_settings(backend, node)
        pending = mesh_build.load_pending_weights(backend, node)
        if pending is None and settings.matrix_index >= 0:
            bnode = bone_by_idx.get(int(settings.matrix_index))
            if bnode is not None:
                skeleton.attach_rigid_to_bone(backend, node, bnode)
                attached += 1
                continue
        if pending is not None:
            if skeleton.attach_mesh_to_skeleton(backend, node, skel_root):
                skinned += 1
                attached += 1
            else:
                warnings.append(
                    f"{backend.get_node_name(node)}: could not bind pending weights to skeleton"
                )
    return attached, skinned


def import_anim_data(
    backend: MaxSceneBackend | None,
    anim: af.AnimFile,
    stem: str,
    options: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
) -> tuple[Any, dict[str, Any], list[str]]:
    """Import an already-loaded `AnimFile` into 3ds Max. Returns `(skeleton_root, stats, warnings)`."""
    if backend is None:
        backend = get_default_backend()
    opts = dict(options or {})
    warn_list = warnings if warnings is not None else []

    if anim.version not in metadata.ANIM_VERSIONS:
        raise AnimImportError(
            f"Unsupported .anim version {anim.version} (supported: {metadata.ANIM_VERSIONS})."
        )

    resolved = af.resolve_all(anim)
    num_frames = len(resolved.translations)
    scale = math3d.resolve_import_scale(
        backend,
        float(opts.get("global_scale", 1.0)),
        bool(opts.get("auto_unit_scale", True)),
    )
    is_building = anim.skeleton_name.strip().lower() == "building"
    is_shogun2 = anim.version in (af.SHOGUN2_VERSION, af.SHOGUN2_NO_HEADER_VERSION)

    root_node, meshes, skel_root = _find_target(backend)
    mode = opts.get("mode")
    if mode is None:
        mode = (
            "SKELETON"
            if (is_building or _looks_like_bindpose(resolved) or (is_shogun2 and skel_root is None))
            else "ANIMATION"
        )

    with backend.undo_block(f"Import Total War Anim ({stem})"):
        created = False
        if mode == "SKELETON":
            existing = _existing_skeleton_for_target(backend, root_node, meshes)
            if existing is not None:
                target = (
                    backend.get_node_name(root_node)
                    if root_node is not None
                    else backend.get_node_name(existing)
                )
                raise AnimImportError(
                    f"'{target}' already has a skeleton ('{backend.get_node_name(existing)}'). "
                    "To apply this file as an animation, select mode='ANIMATION'."
                )
            skel_name = stem if is_building else (anim.skeleton_name or stem)
            skel_root = build_skeleton(
                backend, anim, resolved, skel_name, scale, warn_list, parent_root=root_node
            )
            created = True
        elif skel_root is None:
            raise AnimImportError(
                "No skeleton found in selection/model root, and this .anim does not look "
                "like a bind-pose skeleton (2-3 static frames or 'building'). "
                "Import the skeleton .anim first."
            )
        else:
            ss = metadata.read_skeleton_settings(backend, skel_root)
            stored = ss.skeleton_name if ss is not None else ""
            if (
                stored
                and anim.skeleton_name
                and stored.strip().lower() != anim.skeleton_name.strip().lower()
            ):
                raise AnimImportError(
                    f"'{backend.get_node_name(skel_root)}' is skeleton '{stored}', "
                    f"but this file is for '{anim.skeleton_name}' - wrong skeleton selected?"
                )

        _store_metadata(backend, skel_root, anim)

        keyed = 0
        key_frames = (
            not created
            or is_building
            or (is_shogun2 and num_frames > 1)
            or (num_frames > 1 and bool(opts.get("import_animation", False)))
        )
        if key_frames:
            keyed = apply_animation(backend, skel_root, anim, resolved, scale, warn_list)

        attached = skinned = 0
        if opts.get("attach_meshes", True):
            attached, skinned = attach_meshes_to_skeleton(
                backend, meshes, skel_root, warn_list
            )

        backend.set_selection([skel_root])

    stats = {
        "bones": int(anim.bone_count),
        "frames": int(num_frames),
        "keyed_bones": int(keyed),
        "attached": int(attached),
        "skinned": int(skinned),
        "created_skeleton": created,
        "skeleton_name": anim.skeleton_name,
    }
    return skel_root, stats, warn_list


def import_file(
    backend: MaxSceneBackend | None,
    filepath: str,
    options: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any], list[str]]:
    """Import one `.anim` (v0, v1, v4-v8) file into 3ds Max. Returns `(skeleton_root, stats, warnings)`."""
    if backend is None:
        backend = get_default_backend()
    opts = dict(options or {})
    warnings: list[str] = []

    with open(filepath, "rb") as handle:
        data = handle.read()
    try:
        anim = af.load(data)
    except af.AnimFormatError as exc:
        raise AnimImportError(str(exc)) from exc

    stem = os.path.splitext(os.path.basename(filepath))[0]
    return import_anim_data(backend, anim, stem, opts, warnings)
