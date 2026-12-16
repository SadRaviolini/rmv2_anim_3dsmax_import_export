"""Material preview construction for Total War RMV2 assets in 3ds Max."""

from __future__ import annotations

import os
from typing import Any

from .max_backend import MaxSceneBackend

_TT_DIFFUSE = 0
_TT_NORMAL = 1
_TT_MASK = 3
_TT_SPECULAR = 11
_TT_GLOSS = 12
_TT_BASE_COLOUR = 27
_TT_MATERIAL_MAP = 29

_ALT_EXTENSIONS = (".dds", ".png", ".tga", ".jpg")
_STEM_SUFFIXES = (
    "_su_diffuse",
    "_sp_diffuse",
    "_au_diffuse",
    "_wi_diffuse",
    "_diffuse",
)


def _try_texture_candidate(candidate: str) -> str | None:
    if os.path.isfile(candidate):
        return candidate
    stem = os.path.splitext(candidate)[0]
    for ext in _ALT_EXTENSIONS:
        alt = stem + ext
        if os.path.isfile(alt):
            return alt
    if not os.path.splitext(candidate)[1]:
        for suffix in _STEM_SUFFIXES:
            for ext in _ALT_EXTENSIONS:
                alt = stem + suffix + ext
                if os.path.isfile(alt):
                    return alt
    return None


def resolve_texture_path(
    pack_path: str,
    texture_root: str,
    fallback_dir: str = "",
) -> str | None:
    """Resolve a pack-relative texture path (or seasonal stem) against `texture_root` or `fallback_dir`."""
    if not pack_path:
        return None
    rel = pack_path.replace("\\", os.sep).replace("/", os.sep).lstrip(os.sep)
    if texture_root:
        found = _try_texture_candidate(os.path.join(texture_root, rel))
        if found is not None:
            return found
    if fallback_dir:
        found = _try_texture_candidate(os.path.join(fallback_dir, os.path.basename(rel)))
        if found is not None:
            return found
    return None


def build_material(
    backend: MaxSceneBackend,
    name: str,
    textures: list[tuple[int, str]],
    alpha_mode: str = "OPAQUE",
    texture_root: str = "",
    prefer_standard_for_scanline: bool = True,
    fallback_dir: str = "",
) -> Any:
    """Create and return a 3ds Max preview material from RMV2 texture slots.

    Creates a ``Standard (Legacy)`` material when the active 3ds Max renderer
    is Scanline (and ``prefer_standard_for_scanline`` is True), or a
    ``PhysicalMaterial`` otherwise (such as Arnold).  The exporter always reads
    exact pack-relative texture paths from ``MeshSettings.textures`` in AppData.
    """
    by_type = {int(ttype): path for ttype, path in textures if path}

    def _resolve(ttype: int) -> str | None:
        raw = by_type.get(ttype)
        return resolve_texture_path(raw, texture_root, fallback_dir=fallback_dir) if raw else None

    base_color_path = _resolve(_TT_BASE_COLOUR) or _resolve(_TT_DIFFUSE)
    normal_path = _resolve(_TT_NORMAL)
    material_map_path = _resolve(_TT_MATERIAL_MAP)
    gloss_path = _resolve(_TT_GLOSS)
    specular_path = _resolve(_TT_SPECULAR)
    mask_path = _resolve(_TT_MASK)

    factory = (
        backend.create_standard_material
        if prefer_standard_for_scanline and backend.is_scanline_renderer()
        else backend.create_pbr_material
    )
    return factory(
        name=name,
        base_color_path=base_color_path,
        normal_path=normal_path,
        material_map_path=material_map_path,
        gloss_path=gloss_path,
        specular_path=specular_path,
        mask_path=mask_path,
        alpha_mode=alpha_mode,
    )


def build_multi_sub_material(
    backend: MaxSceneBackend,
    name: str,
    sub_specs: list[tuple[int, str, list[tuple[int, str]], str]],
    texture_root: str = "",
    prefer_standard_for_scanline: bool = True,
    fallback_dir: str = "",
) -> Any:
    """Create a Multi/Sub-Object material (or single material if only one slot exists)."""
    if not sub_specs:
        return build_material(
            backend=backend,
            name=name,
            textures=[],
            alpha_mode="OPAQUE",
            texture_root=texture_root,
            prefer_standard_for_scanline=prefer_standard_for_scanline,
            fallback_dir=fallback_dir,
        )
    sub_mats: list[Any] = []
    sub_names: list[str] = []
    mat_ids: list[int] = []
    for mat_id, sub_name, textures, alpha_mode in sub_specs:
        mat = build_material(
            backend=backend,
            name=sub_name,
            textures=textures,
            alpha_mode=alpha_mode,
            texture_root=texture_root,
            prefer_standard_for_scanline=prefer_standard_for_scanline,
            fallback_dir=fallback_dir,
        )
        sub_mats.append(mat)
        sub_names.append(sub_name)
        mat_ids.append(int(mat_id))
    if len(sub_mats) == 1:
        return sub_mats[0]
    return backend.create_multi_sub_material(
        name=name,
        sub_materials=sub_mats,
        sub_names=sub_names,
        material_ids=mat_ids,
    )
