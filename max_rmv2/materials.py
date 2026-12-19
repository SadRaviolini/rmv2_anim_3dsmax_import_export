"""Material preview construction for Total War RMV2 assets in 3ds Max."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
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


def _find_file_ci(candidate: str) -> str | None:
    """Return `candidate` if present, or a case-insensitive match in its directory."""
    if os.path.isfile(candidate):
        return candidate
    parent = os.path.dirname(candidate)
    target = os.path.basename(candidate).lower()
    if not parent or not target or not os.path.isdir(parent):
        return None
    try:
        for entry in os.listdir(parent):
            if entry.lower() == target:
                full = os.path.join(parent, entry)
                if os.path.isfile(full):
                    return full
    except OSError:
        return None
    return None


def _try_texture_candidate(
    candidate: str,
    *,
    texture_type: int = _TT_DIFFUSE,
) -> str | None:
    hit = _find_file_ci(candidate)
    if hit is not None:
        return hit
    stem, raw_ext = os.path.splitext(candidate)
    if raw_ext or int(texture_type) != _TT_NORMAL:
        for ext in _ALT_EXTENSIONS:
            hit = _find_file_ci(stem + ext)
            if hit is not None:
                return hit
    if not raw_ext:
        suffixes = (
            _NORMAL_STEM_SUFFIXES
            if int(texture_type) == _TT_NORMAL
            else _DIFFUSE_STEM_SUFFIXES
        )
        for suffix in suffixes:
            for ext in _ALT_EXTENSIONS:
                hit = _find_file_ci(stem + suffix + ext)
                if hit is not None:
                    return hit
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
                    hit = _find_file_ci(base_stem + suffix + ext)
                    if hit is not None:
                        return hit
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
    basename = os.path.basename(rel)
    if texture_root:
        for cand in (
            os.path.join(texture_root, rel),
            os.path.join(texture_root, "buildings", "aaa_textures", basename),
            os.path.join(texture_root, "aaa_textures", basename),
        ):
            found = _try_texture_candidate(cand, texture_type=texture_type)
            if found is not None:
                return found
    if fallback_dir:
        species_dir = os.path.basename(os.path.normpath(fallback_dir))
        parent_dir = os.path.dirname(os.path.normpath(fallback_dir))
        search_dirs = [
            fallback_dir,
            os.path.join(parent_dir, "aaa_textures"),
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


_LOD_TOKEN_RE = re.compile(r"_lod\d+", re.IGNORECASE)
_TRAILING_LOD_RE = re.compile(r"_lod\d+$", re.IGNORECASE)


def strip_lod_tokens(name: str) -> str:
    """Remove `_lodNN` tokens from a mesh/material name while preserving surrounding segments."""
    raw = str(name or "")
    cleaned = _LOD_TOKEN_RE.sub("", raw)
    cleaned = re.sub(r"__+", "_", cleaned)
    if cleaned.endswith("_") and not raw.endswith("_"):
        cleaned = cleaned.rstrip("_")
    return cleaned or raw


def lod_family_key(filepath: str) -> tuple[str, str] | None:
    """Return `(dir_lower, stem_without_lod_lower)` when a filename ends with `_lodNN`, else None."""
    stem = os.path.splitext(os.path.basename(filepath))[0]
    m = _TRAILING_LOD_RE.search(stem)
    if not m or m.start() == 0:
        return None
    base = stem[: m.start()]
    parent = os.path.dirname(os.path.abspath(filepath)).lower()
    return (parent, base.lower())


def lod_family_base_name(filepath: str) -> str:
    """Return a filename stem with any trailing `_lodNN` suffix removed."""
    stem = os.path.splitext(os.path.basename(filepath))[0]
    m = _TRAILING_LOD_RE.search(stem)
    if m and m.start() > 0:
        return stem[: m.start()]
    return stem


@dataclass(frozen=True)
class SubMaterialKey:
    """Exact, assumption-free material & vertex-type identity for one subobject."""

    material_id: int | None
    vertex_format: int | str
    shader_name: str
    alpha_mode: tuple[str, str]
    render_flag: int
    textures: tuple[tuple[int, str], ...]
    texture_flags: tuple[int, ...] = ()
    identity_name: str = ""


def make_sub_material_key(
    *,
    material_id: int | None,
    vertex_format: int | str,
    shader_name: str = "",
    raw_alpha_mode: str = "OPAQUE",
    preview_alpha_mode: str = "OPAQUE",
    render_flag: int = 0,
    raw_textures: list[tuple[int, str]] | tuple[tuple[int, str], ...] = (),
    preview_textures: list[tuple[int, str]] | tuple[tuple[int, str], ...] = (),
    texture_flags: list[int] | tuple[int, ...] = (),
    part_name: str = "",
) -> SubMaterialKey:
    """Build an exact `SubMaterialKey` without assuming sharing across differing types.

    Two subobjects produce equal keys only when their material type, vertex
    format, shader, alpha mode, render flags, texture flags, and normalized
    texture paths all match. When a subobject carries no textures at all (for
    example VWM skinned parts), its LOD-stripped part name is also included so
    distinct untextured parts never collide.
    """
    norm_raw = {
        (int(t), str(p).replace("\\", "/").strip().lower())
        for t, p in raw_textures
        if str(p).strip()
    }
    norm_preview = {
        (int(t), str(p).replace("\\", "/").strip().lower())
        for t, p in preview_textures
        if str(p).strip()
    }
    combined_tex = tuple(sorted(norm_raw | norm_preview))
    ident = "" if combined_tex else strip_lod_tokens(part_name).lower()
    return SubMaterialKey(
        material_id=int(material_id) if material_id is not None else None,
        vertex_format=(
            int(vertex_format)
            if isinstance(vertex_format, int) and not isinstance(vertex_format, bool)
            else str(vertex_format)
        ),
        shader_name=str(shader_name or "").strip().lower(),
        alpha_mode=(
            str(raw_alpha_mode or "OPAQUE").strip().upper(),
            str(preview_alpha_mode or "OPAQUE").strip().upper(),
        ),
        render_flag=int(render_flag),
        textures=combined_tex,
        texture_flags=tuple(int(f) for f in texture_flags),
        identity_name=ident,
    )


@dataclass(frozen=True)
class SubMaterialEntry:
    """One subobject's material specification submitted to `plan_lod_materials`."""

    key: SubMaterialKey
    name: str
    preview_textures: list[tuple[int, str]]
    preview_alpha: str
    fallback_dir: str = ""


@dataclass
class LodMaterialAssignment:
    """Resolved material and 1-based Material IDs for one LOD entry."""

    group_index: int
    material_name: str
    mat_ids: list[int]
    material: Any = None


def plan_lod_materials(
    backend: MaxSceneBackend,
    lod_entries: list[tuple[str, list[SubMaterialEntry]]],
    *,
    shared_base_name: str,
    build_materials: bool = True,
    texture_root: str = "",
    prefer_standard_for_scanline: bool = True,
    default_fallback_dir: str = "",
) -> list[LodMaterialAssignment]:
    """Group compatible LODs by shared exact `SubMaterialKey`s and build one material per group.

    LODs within the same object / destruct-level scope are placed into the same
    connected component if and only if they share at least one identical
    `SubMaterialKey` (matching material ID, vertex format, shader, alpha mode,
    render/texture flags, and textures). Within each group:

    - Unique `SubMaterialKey`s receive deterministic 1-based Material IDs in
      order of first appearance across LODs (most detailed LOD first).
    - Duplicate sub-materials within a single LOD reuse the same Material ID
      slot rather than creating duplicate sub-material instances.
    - A single Multi/Sub-Object material (or a standalone single material when
      the group has only 1 unique sub-material) is created and assigned to
      every LOD in the group.
    - Disjoint LODs (e.g. a tree billboard LOD using `VF_POSITION_UV` +
      `MAT_TREE_BILLBOARD`, or a building LOD using a different texture atlas /
      vertex format) remain in separate groups and receive their own unique
      materials.
    """
    n = len(lod_entries)
    if n == 0:
        return []

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    first_lod_by_key: dict[SubMaterialKey, int] = {}
    for lod_idx, (_lod_name, entries) in enumerate(lod_entries):
        if not entries:
            continue
        for entry in entries:
            prev_idx = first_lod_by_key.get(entry.key)
            if prev_idx is None:
                first_lod_by_key[entry.key] = lod_idx
            else:
                _union(prev_idx, lod_idx)

    components_by_root: dict[int, list[int]] = {}
    for lod_idx, (_lod_name, entries) in enumerate(lod_entries):
        if not entries:
            continue
        components_by_root.setdefault(_find(lod_idx), []).append(lod_idx)

    ordered_components = sorted(components_by_root.values(), key=lambda c: c[0])
    multi_lod_comp_count = sum(1 for c in ordered_components if len(c) > 1)
    multi_lod_seen = 0

    assignments: list[LodMaterialAssignment | None] = [None] * n
    clean_base = strip_lod_tokens(shared_base_name) or shared_base_name

    for group_idx, comp in enumerate(ordered_components):
        is_multi_lod = len(comp) > 1
        if is_multi_lod:
            multi_lod_seen += 1
            if multi_lod_comp_count == 1 or multi_lod_seen == 1:
                comp_mat_name = clean_base
            else:
                comp_mat_name = f"{clean_base}_mat{multi_lod_seen}"
        else:
            comp_mat_name = lod_entries[comp[0]][0]

        slot_id_by_key: dict[SubMaterialKey, int] = {}
        rep_entry_by_key: dict[SubMaterialKey, SubMaterialEntry] = {}
        ordered_keys: list[SubMaterialKey] = []

        for lod_idx in comp:
            for entry in lod_entries[lod_idx][1]:
                if entry.key not in slot_id_by_key:
                    slot_id_by_key[entry.key] = len(ordered_keys) + 1
                    rep_entry_by_key[entry.key] = entry
                    ordered_keys.append(entry.key)

        built_mat: Any = None
        if build_materials and ordered_keys:
            sub_mats: list[Any] = []
            sub_names: list[str] = []
            mat_ids: list[int] = []
            used_sub_names: set[str] = set()
            for key in ordered_keys:
                slot_id = slot_id_by_key[key]
                rep = rep_entry_by_key[key]
                if is_multi_lod:
                    sname = strip_lod_tokens(rep.name) or f"{comp_mat_name}_mat{slot_id}"
                    if len(ordered_keys) == 1 and sname.lower() == f"{comp_mat_name}_mat1".lower():
                        sname = comp_mat_name
                else:
                    sname = rep.name
                if sname.lower() in used_sub_names:
                    sname = f"{sname}_{slot_id}"
                used_sub_names.add(sname.lower())
                sub_mat = build_material(
                    backend=backend,
                    name=sname,
                    textures=rep.preview_textures,
                    alpha_mode=rep.preview_alpha,
                    texture_root=texture_root,
                    prefer_standard_for_scanline=prefer_standard_for_scanline,
                    fallback_dir=rep.fallback_dir or default_fallback_dir,
                )
                sub_mats.append(sub_mat)
                sub_names.append(sname)
                mat_ids.append(slot_id)

            if len(sub_mats) == 1:
                built_mat = sub_mats[0]
            else:
                built_mat = backend.create_multi_sub_material(
                    name=comp_mat_name,
                    sub_materials=sub_mats,
                    sub_names=sub_names,
                    material_ids=mat_ids,
                )

        for lod_idx in comp:
            ids = [slot_id_by_key[e.key] for e in lod_entries[lod_idx][1]]
            assignments[lod_idx] = LodMaterialAssignment(
                group_index=group_idx,
                material_name=comp_mat_name,
                mat_ids=ids,
                material=built_mat,
            )

    out: list[LodMaterialAssignment] = []
    for lod_idx in range(n):
        asgn = assignments[lod_idx]
        if asgn is None:
            out.append(
                LodMaterialAssignment(
                    group_index=-1,
                    material_name=lod_entries[lod_idx][0],
                    mat_ids=[],
                    material=None,
                )
            )
        else:
            out.append(asgn)
    return out

