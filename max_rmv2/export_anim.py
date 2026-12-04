"""Exporter: 3ds Max bone hierarchy & animation -> .anim (v0, v1, v4-v8)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from tw_formats import anim_format as af

from . import math3d, metadata, skeleton
from .max_backend import MaxSceneBackend, get_default_backend


class AnimExportError(Exception):
    """Raised when a skeleton/animation cannot be exported to .anim."""


def _bone_table(
    backend: MaxSceneBackend,
    skel_root: Any,
) -> tuple[list[af.AnimBone], list[Any], dict[int, int]]:
    pairs = skeleton.bone_index_pairs(backend, skel_root)
    if not pairs:
        raise AnimExportError(
            f"Skeleton '{backend.get_node_name(skel_root)}' has no bones"
        )

    handle_to_index = {
        backend.get_node_handle(bone): idx for idx, bone in pairs
    }
    anim_bones: list[af.AnimBone] = []
    bones_ordered: list[Any] = []
    parent_by_pos: dict[int, int] = {}

    for pos, (index, bone) in enumerate(pairs):
        bname = backend.get_node_name(bone)
        parent_node = backend.get_node_parent(bone)
        parent = -1
        if parent_node is not None and parent_node is not skel_root:
            ph = backend.get_node_handle(parent_node)
            if ph in handle_to_index:
                parent = handle_to_index[ph]
                if parent >= index:
                    raise AnimExportError(
                        f"Bone '{bname}' (index {index}) has parent "
                        f"'{backend.get_node_name(parent_node)}' (index {parent}); "
                        "parents must precede children."
                    )
        anim_bones.append(af.AnimBone(name=bname, parent=parent))
        bones_ordered.append(bone)
        parent_by_pos[pos] = parent

    return anim_bones, bones_ordered, parent_by_pos


def _stored_events(
    settings: metadata.SkeletonSettings | None,
    warnings: list[str],
) -> list[tuple[str, ...]]:
    if settings is None:
        return []
    raw = (settings.events_json or "").strip()
    if not raw:
        return []
    try:
        events = json.loads(raw)
        return [tuple(str(v) for v in event) for event in events]
    except (ValueError, TypeError) as exc:
        warnings.append(
            f"Events metadata could not be read back ({exc}); exporting without events"
        )
        return []


def _stored_extra_event_blocks(
    settings: metadata.SkeletonSettings | None,
    warnings: list[str],
) -> list[list[tuple[str, ...]]]:
    if settings is None:
        return []
    raw = (settings.extra_event_blocks_json or "").strip()
    if not raw:
        return []
    try:
        blocks = json.loads(raw)
        return [[tuple(str(v) for v in event) for event in block] for block in blocks]
    except (ValueError, TypeError) as exc:
        warnings.append(
            f"Extra event blocks could not be read back ({exc}); exporting without them"
        )
        return []


def build_anim(
    backend: MaxSceneBackend,
    options: dict[str, Any],
    warnings: list[str],
) -> tuple[af.AnimFile, Any, int]:
    """Build `AnimFile` from the selected skeleton in 3ds Max."""
    skel_root = skeleton.find_context_skeleton(backend)
    if skel_root is None:
        raise AnimExportError("Select a skeleton or skinned mesh to export a .anim")

    ss = metadata.read_skeleton_settings(backend, skel_root)
    default_ver = ss.anim_version if ss is not None else 7
    raw_ver = options.get("version")
    version = int(default_ver if raw_ver is None else raw_ver)
    if version not in metadata.ANIM_VERSIONS:
        raise AnimExportError(
            f"Unsupported .anim export version {version} (supported: {metadata.ANIM_VERSIONS})."
        )

    mode = str(options.get("mode", "ANIMATION"))
    scale = math3d.resolve_export_scale(
        backend,
        float(options.get("global_scale", 1.0)),
        bool(options.get("auto_unit_scale", True)),
    )

    skeleton_name = (
        str(options.get("skeleton_name", ""))
        or (ss.skeleton_name if ss is not None else "")
        or backend.get_node_name(skel_root)
    )
    stored_flags = (
        [f.strip() for f in ss.flags.split(",") if f.strip()]
        if ss is not None
        else []
    )
    flags = stored_flags if version > 6 else []

    raw_fps = float(options.get("frame_rate", 0.0))
    frame_rate = (
        raw_fps
        or (ss.anim_fps if ss is not None else 0.0)
        or backend.get_frame_rate()
        or 20.0
    )

    anim_bones, bones_ordered, _ = _bone_table(backend, skel_root)
    bone_count = len(anim_bones)
    index_to_pos = {
        idx: pos for pos, (idx, _) in enumerate(skeleton.bone_index_pairs(backend, skel_root))
    }

    if mode == "BINDPOSE":
        # Sample current/rest pose as two identical frames matching CA skeleton files
        cur_frame = backend.get_current_frame()
        sampled = backend.sample_bone_world_transforms(bones_ordered, cur_frame, cur_frame)
        world_frames = np.concatenate([sampled, sampled], axis=0)
        duration: float | None = len(world_frames) / frame_rate
    else:
        rng_start, rng_end = backend.get_animation_range()
        frame_start = int(options.get("frame_start", rng_start))
        frame_end = int(options.get("frame_end", rng_end))
        if frame_end < frame_start:
            raise AnimExportError(f"Empty frame range {frame_start}..{frame_end}")
        world_frames = backend.sample_bone_world_transforms(
            bones_ordered, frame_start, frame_end
        )
        duration = None

    num_frames = len(world_frames)
    translations = np.zeros((num_frames, bone_count, 3), dtype=np.float32)
    rotations = np.zeros((num_frames, bone_count, 4), dtype=np.float32)

    skel_world = backend.get_node_transform_mat4(skel_root)
    inv_skel_world = np.linalg.inv(skel_world)

    for f in range(num_frames):
        for pos in range(bone_count):
            w_bone = world_frames[f, pos]
            parent_idx = anim_bones[pos].parent
            if 0 <= parent_idx and parent_idx in index_to_pos:
                w_parent = world_frames[f, index_to_pos[parent_idx]]
                local = np.linalg.inv(w_parent) @ w_bone
            else:
                local = inv_skel_world @ w_bone
            t_max, q_wxyz, _ = math3d.decompose_mat4(local)
            translations[f, pos] = math3d.max_to_game_v(t_max * scale)
            rotations[f, pos] = math3d.max_quat_wxyz_to_game_xyzw(q_wxyz)

    math3d.keep_quaternion_hemisphere(rotations)

    anim = af.build_simple(
        version=version,
        skeleton_name=skeleton_name,
        frame_rate=frame_rate,
        bones=anim_bones,
        translations=translations,
        rotations=rotations,
        flags=flags,
        duration=duration,
    )
    if ss is not None:
        anim.header_type = int(ss.anim_header_type)
        anim.has_event_block = bool(ss.has_event_block)
        anim.events = _stored_events(ss, warnings)
        anim.extra_event_blocks = _stored_extra_event_blocks(ss, warnings)

    return anim, skel_root, num_frames


def export_file(
    backend: MaxSceneBackend | None,
    filepath: str,
    options: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Export skeleton / animation to `filepath`. Returns `(stats, warnings)`."""
    if backend is None:
        backend = get_default_backend()
    warnings: list[str] = []
    anim, _, num_frames = build_anim(backend, dict(options or {}), warnings)
    blob = af.save(anim)
    with open(filepath, "wb") as handle:
        handle.write(blob)

    stats = {
        "bones": len(anim.bones),
        "frames": int(num_frames),
        "skeleton_name": anim.skeleton_name,
        "bytes": len(blob),
    }
    return stats, warnings
