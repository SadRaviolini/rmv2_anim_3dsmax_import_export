"""Exporter: 3ds Max scene -> .rigid_model_animation (ARM + embedded headerless .anim)."""

from __future__ import annotations

from typing import Any

from tw_formats import anim_format as af
from tw_formats import arm_format as armf

from . import export_anim, export_arm, export_rmv2
from .max_backend import MaxSceneBackend, get_default_backend


class RmaExportError(Exception):
    """Raised when scene objects/animation cannot be exported to .rigid_model_animation."""


def export_file(
    backend: MaxSceneBackend | None,
    filepath: str,
    options: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Export ARM meshes + embedded headerless `.anim` to `.rigid_model_animation`."""
    if backend is None:
        backend = get_default_backend()
    opts = dict(options or {})
    warnings: list[str] = []

    root, lods = export_rmv2.gather_lods(backend, opts)
    objs = [o for _, grp in lods[:1] for o in grp]
    if not objs:
        objs = [o for _, grp in lods for o in grp]
    if not objs:
        raise RmaExportError("Nothing to export: no mesh objects selected or found")

    try:
        arm, arm_stats = export_arm.build_arm_file(
            backend, root, objs, opts, warnings, is_rigid=False
        )
    except export_arm.ArmExportError as exc:
        raise RmaExportError(str(exc)) from exc

    anim_path = str(opts.get("anim_path", "") or "").strip()
    if anim_path:
        with open(anim_path, "rb") as handle:
            anim_bytes = handle.read()
        try:
            anim = af.load(anim_bytes)
        except af.AnimFormatError as exc:
            raise RmaExportError(f"External .anim '{anim_path}' failed to parse: {exc}") from exc
        anim.version = af.SHOGUN2_NO_HEADER_VERSION
        anim_blob = af.save(anim)
        num_frames = anim.parts[0].frame_count if anim.parts else 0
        bone_count = anim.bone_count
    else:
        anim_opts = {
            "version": af.SHOGUN2_NO_HEADER_VERSION,
            "mode": "ANIMATION",
            "global_scale": float(opts.get("global_scale", 1.0)),
            "auto_unit_scale": bool(opts.get("auto_unit_scale", True)),
        }
        if "frame_start" in opts:
            anim_opts["frame_start"] = int(opts["frame_start"])
        if "frame_end" in opts:
            anim_opts["frame_end"] = int(opts["frame_end"])
        try:
            anim, _, num_frames = export_anim.build_anim(backend, anim_opts, warnings)
        except export_anim.AnimExportError as exc:
            raise RmaExportError(str(exc)) from exc
        anim_blob = af.save(anim)
        bone_count = anim.bone_count

    arm.trailing = anim_blob
    blob = armf.save(arm)
    with open(filepath, "wb") as handle:
        handle.write(blob)

    stats = {
        "meshes": int(arm_stats.get("meshes", 0)),
        "vertices": int(arm_stats.get("vertices", 0)),
        "triangles": int(arm_stats.get("triangles", 0)),
        "bones": int(bone_count),
        "frames": int(num_frames),
        "bytes": len(blob),
        "version": int(arm.version),
    }
    return stats, warnings
