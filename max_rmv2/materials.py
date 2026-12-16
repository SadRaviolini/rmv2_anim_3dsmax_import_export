"""Material preview construction for Total War RMV2 assets in 3ds Max."""

from __future__ import annotations

import os
from typing import Any

from tw_formats import rmv2_format as rf

from .max_backend import MaxSceneBackend

_TT_DIFFUSE = 0
_TT_NORMAL = 1
_TT_MASK = 3
_TT_SPECULAR = 11
_TT_GLOSS = 12
_TT_BASE_COLOUR = 27
_TT_MATERIAL_MAP = 29

_ALT_EXTENSIONS = (".dds", ".png", ".tga", ".jpg")
_DIFFUSE_STEM_SUFFIXES = (
    "_su_diffuse",
    "_sp_diffuse",
    "_au_diffuse",
    "_wi_diffuse",
    "_diffuse",
)
_STEM_SUFFIXES = _DIFFUSE_STEM_SUFFIXES
_NORMAL_STEM_SUFFIXES = (
    "_su_normal",
    "_sp_normal",
    "_au_normal",
    "_wi_normal",
    "_normal",
)


_ATTILA_PLACEHOLDER_STEMS = frozenset(
    {
        "test_gray",
        "test_grey",
        "test_gloss",
        "test_gloss_map",
        "test_black",
        "test_material_map",
        "flatnormal",
        "flat_normal",
    }
)


def _is_attila_placeholder_texture(pack_path: str) -> bool:
    stem = os.path.splitext(os.path.basename(pack_path.replace("\\", "/")))[0].lower()
    return stem in _ATTILA_PLACEHOLDER_STEMS


def _try_texture_candidate(
    candidate: str,
    *,
    texture_type: int = _TT_DIFFUSE,
) -> str | None:
    if os.path.isfile(candidate):
        return candidate
    stem, raw_ext = os.path.splitext(candidate)
    if raw_ext or int(texture_type) != _TT_NORMAL:
        for ext in _ALT_EXTENSIONS:
            alt = stem + ext
            if os.path.isfile(alt):
                return alt
    if not raw_ext:
        suffixes = (
            _NORMAL_STEM_SUFFIXES
            if int(texture_type) == _TT_NORMAL
            else _DIFFUSE_STEM_SUFFIXES
        )
        for suffix in suffixes:
            for ext in _ALT_EXTENSIONS:
                alt = stem + suffix + ext
                if os.path.isfile(alt):
                    return alt
    elif int(texture_type) in (_TT_DIFFUSE, _TT_BASE_COLOUR):
        # Seasonal diffuse fallback for Attila/Rome II vegetation textures
        # (e.g. foo_diffuse.dds <-> foo_su_diffuse.dds / _sp_ / _au_ / _wi_).
        lower_stem = stem.lower()
        base_stem: str | None = None
        for suffix in _DIFFUSE_STEM_SUFFIXES:
            if lower_stem.endswith(suffix):
                base_stem = stem[: len(stem) - len(suffix)]
                break
        if base_stem:
            for suffix in _DIFFUSE_STEM_SUFFIXES:
                for ext in _ALT_EXTENSIONS:
                    alt = base_stem + suffix + ext
                    if os.path.isfile(alt):
                        return alt
    return None


def resolve_texture_path(
    pack_path: str,
    texture_root: str,
    fallback_dir: str = "",
    *,
    texture_type: int = _TT_DIFFUSE,
) -> str | None:
    """Resolve a pack-relative texture path (or seasonal stem) against `texture_root` or `fallback_dir`."""
    if not pack_path:
        return None
    rel = pack_path.replace("\\", os.sep).replace("/", os.sep).lstrip(os.sep)
    if texture_root:
        found = _try_texture_candidate(
            os.path.join(texture_root, rel), texture_type=texture_type
        )
        if found is not None:
            return found
    if fallback_dir:
        basename = os.path.basename(rel)
        species_dir = os.path.basename(os.path.normpath(fallback_dir))
        parent_dir = os.path.dirname(os.path.normpath(fallback_dir))
        search_dirs = [
            fallback_dir,
            os.path.join(parent_dir, "textures", species_dir),
            os.path.join(parent_dir, "textures"),
        ]
        for sdir in search_dirs:
            found = _try_texture_candidate(
                os.path.join(sdir, basename),
                texture_type=texture_type,
            )
            if found is not None:
                return found
    return None


def preview_textures_and_alpha(
    material_id: int | None,
    textures: list[tuple[int, str]],
    default_alpha: str = "OPAQUE",
) -> tuple[list[tuple[int, str]], str]:
    """Return `(preview_textures, alpha_mode)` for 3ds Max viewport materials.

    Shogun 2 tree branch/leaf/decal materials store a single base stem in
    binary (`texture_path_stem`), from which the engine loads both diffuse and
    normal maps at runtime. Grass (`3`) and tree billboards (`8`) load only the
    diffuse texture (no normal map) with alpha cutout.

    Attila / Rome II `tree` (`74`) is opaque bark, while `tree_leaf` (`75`),
    `tree_billboard_material` (`89`), and `grass` (`69`) use alpha cutout and
    skip engine placeholder slots (`test_gray`, `test_gloss_map`, etc.) for
    clean viewport previews.
    """
    tex_list = [(int(t), p) for t, p in textures if p]
    if material_id is None:
        return tex_list, default_alpha
    mid = int(material_id)
    if mid in (
        rf.MAT_S2_TREE_BRANCH,
        rf.MAT_S2_TREE_LEAF,
        rf.MAT_S2_TREE_BRANCH_LEGACY,
        rf.MAT_S2_TREE_LEAF_LEGACY,
        rf.MAT_S2_TREE_DECAL,
    ):
        by_type = {t: p for t, p in tex_list}
        if _TT_NORMAL not in by_type and _TT_DIFFUSE in by_type:
            tex_list.append((_TT_NORMAL, by_type[_TT_DIFFUSE]))
        alpha = (
            "OPAQUE"
            if mid in (rf.MAT_S2_TREE_BRANCH, rf.MAT_S2_TREE_BRANCH_LEGACY)
            else "TRANSPARENT"
        )
        return tex_list, alpha
    if mid in (rf.MAT_S2_GRASS, rf.MAT_S2_TREE_BILLBOARD):
        return tex_list, "TRANSPARENT"
    if mid in rf.ATTILA_VEG_MATERIAL_IDS:
        filtered = [
            (t, p)
            for t, p in tex_list
            if not _is_attila_placeholder_texture(p)
        ]
        alpha = "OPAQUE" if mid == rf.MAT_TREE else "TRANSPARENT"
        return filtered, alpha
    return tex_list, default_alpha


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
        return (
            resolve_texture_path(
                raw, texture_root, fallback_dir=fallback_dir, texture_type=ttype
            )
            if raw
            else None
        )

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
