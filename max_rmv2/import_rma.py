"""Importer: .rigid_model_animation (ARM + embedded headerless .anim) -> 3ds Max."""

from __future__ import annotations

import os
from typing import Any

from tw_formats import anim_format as af
from tw_formats import arm_format as armf

from . import import_anim, import_arm
from .max_backend import MaxSceneBackend, get_default_backend


class RmaImportError(Exception):
    """Raised when a .rigid_model_animation file cannot be imported."""


def import_file(
    backend: MaxSceneBackend | None,
    filepath: str,
    options: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any], list[str]]:
    """Import one `.rigid_model_animation` file (embedded skeleton/clip + ARM meshes)."""
    if backend is None:
        backend = get_default_backend()
    opts = dict(options or {})
    warnings: list[str] = []

    with open(filepath, "rb") as handle:
        data = handle.read()
    try:
        arm = armf.load(data, allow_trailing=True)
    except armf.ArmFormatError as exc:
        raise RmaImportError(str(exc)) from exc

    stem = os.path.splitext(os.path.basename(filepath))[0]
    anim_stats: dict[str, Any] = {}
    skel_root = None

    if arm.trailing and opts.get("import_skeleton", True):
        try:
            anim = af.load(arm.trailing)
        except af.AnimFormatError as exc:
            raise RmaImportError(f"Embedded animation could not be decoded: {exc}") from exc
        anim_opts = {
            "mode": "SKELETON",
            "import_animation": True,
            "attach_meshes": False,
            "global_scale": float(opts.get("global_scale", 1.0)),
            "auto_unit_scale": bool(opts.get("auto_unit_scale", True)),
        }
        skel_root, anim_stats, anim_warnings = import_anim.import_anim_data(
            backend, anim, f"{stem}_skeleton", anim_opts, warnings
        )
        del anim_warnings
        backend.set_selection([skel_root])
    elif not arm.trailing:
        warnings.append("File carries no trailing animation clip; importing meshes only")

    arm_opts = dict(opts, attach_skeleton=True)
    root, arm_stats, _ = import_arm.import_arm_file(
        backend,
        arm,
        stem,
        arm_opts,
        warnings,
        is_rigid=False,
    )

    stats = {
        "meshes": int(arm_stats.get("meshes", 0)),
        "vertices": int(arm_stats.get("vertices", 0)),
        "triangles": int(arm_stats.get("triangles", 0)),
        "bones": int(anim_stats.get("bones", 0)),
        "frames": int(anim_stats.get("frames", 0)),
        "version": int(arm.version),
        "nodes": list(arm_stats.get("nodes", [])),
    }
    return root, stats, warnings
