"""Metadata schemas and 3ds Max AppData serialization for Total War assets.

Pure Python + JSON (no `pymxs` dependency) so all serialization logic and
default rules are unit-testable outside 3ds Max.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Self

from tw_formats import rmv2_format as rf

APP_DATA_CLASS_ID = (0x5457524D, 0x32303236)
APP_DATA_SLOT_META = 0
APP_DATA_SLOT_PENDING_WEIGHTS = 1
APP_DATA_SLOT_EXTRA_ATTRS = 2

RMV2_VERSIONS = (0, 1, 2, 3, 5, 6, 7, 8)
ANIM_VERSIONS = (0, 1, 4, 5, 6, 7, 8)
ARM_VERSIONS = (0, 1, 2, 3, 4, 5)
WINDOWS_VERSIONS = (1, 2, 3, 4, 5)
VMPF_VERSIONS = (0, 2, 3)
VWM_VERSIONS = (0, 1)

VMPF_SKINNED = "VMPF_SKINNED"
VMPF_RIGID = "VMPF_RIGID"

CONTAINER_ITEMS: list[tuple[str, str, str]] = [
    ("RMV2", "RMV2 (.rigid_model_v2)", "Total War Rigid Model v2 container (Shogun 2 through Warhammer 3)"),
    ("ARM", "ARM (.animatable_rigid_model)", "Animatable Rigid Model — rigid pieces attached to skeleton bones (Empire / Napoleon / Shogun 2)"),
    ("RIGID", "Rigid Model (.rigid_model)", "Static Rigid Model with overall bounding box (Empire / Napoleon / Shogun 2)"),
    ("WINDOWS", "Windows Model (.windows_model)", "Named building windows/doors model with overall bounding box (Empire / Napoleon / Shogun 2)"),
    ("VMPF", "VMPF (.variant_part_mesh)", "Variant Part Mesh — Shogun 2 unit parts (skinned or rigid/named library)"),
    ("VWM", "VWM (.variant_weighted_mesh)", "Variant Weighted Mesh — Empire & Napoleon multi-influence unit parts + rigid attachments"),
]

RMV2_VERSION_ITEMS: list[tuple[int, str, str]] = [
    (8, "v8 (Warhammer 3)", "RMV2 v8 — Total War: Warhammer III"),
    (7, "v7 (Warhammer 1-2 / Troy / 3K / Pharaoh)", "RMV2 v7 — Warhammer I/II, Three Kingdoms, Troy, Pharaoh"),
    (6, "v6 (Attila / Thrones of Britannia)", "RMV2 v6 — Attila & Thrones of Britannia"),
    (5, "v5 (Rome 2)", "RMV2 v5 — Total War: Rome II (UTF-16 strings)"),
    (3, "v3 (Rome 2 UI / Shogun 2)", "RMV2 v3 — Shogun 2 material layout (also used for Rome II 3D UI)"),
    (2, "v2 (Shogun 2)", "RMV2 v2 — Shogun 2 standard models, grass & trees/billboards"),
    (1, "v1 (Shogun 2)", "RMV2 v1 — Early Shogun 2 models, shrubs, props & legacy .tree_mesh (no shader name in material)"),
    (0, "v0 (Early Shogun 2 / Empire)", "RMV2 v0 — Early Shogun 2 / Empire layout, grass & burned decals (no model metadata block or shader name)"),
]

ARM_VERSION_ITEMS: list[tuple[int, str, str]] = [
    (5, "v5 (Shogun 2)", "ARM/Rigid v5 — 4 texture slots, shader parameters, colour + UV0 + UV1"),
    (4, "v4 (Napoleon / Shogun 2)", "ARM/Rigid v4 — 4 texture slots, shader parameters, colour + UV0 + UV1"),
    (3, "v3 (Shogun 2, no params)", "ARM/Rigid v3 — 4 texture slots, colour + UV0 + UV1, no shader parameters"),
    (2, "v2 (Shogun 2, 3 textures)", "ARM/Rigid v2 — 3 texture slots, colour + UV0, no shader parameters"),
    (1, "v1 (Empire / Napoleon)", "ARM/Rigid v1 — 1 diffuse texture slot, colour + UV0, no shader parameters"),
    (0, "Headerless (v0)", "Headerless ARM/Rigid v0 — 1 diffuse texture slot, UV0 only, no colour or parameters"),
]

WINDOWS_VERSION_ITEMS: list[tuple[int, str, str]] = [
    (5, "v5 (Napoleon / Shogun 2)", "Windows Model v5 — 4 texture slots, shader parameters, colour + UV0 + UV1"),
    (4, "v4 (Empire / Napoleon)", "Windows Model v4 — 4 texture slots, shader parameters, colour + UV0 + UV1"),
    (3, "v3 (no params)", "Windows Model v3 — 4 texture slots, colour + UV0 + UV1, no shader parameters"),
    (2, "v2 (3 textures)", "Windows Model v2 — 3 texture slots, colour + UV0, no shader parameters"),
    (1, "v1 (1 texture)", "Windows Model v1 — 1 diffuse texture slot, colour + UV0, no shader parameters"),
]

VMPF_VERSION_ITEMS: list[tuple[int, str, str]] = [
    (3, "v3 (Shogun 2)", "VMPF v3 — stores skeleton name plus 3 material set names in trailer"),
    (2, "v2 (Shogun 2, single mat)", "VMPF v2 — stores skeleton name in trailer; omits trailing material set names"),
    (0, "v0 (Shogun 2 early)", "VMPF v0 — early Shogun 2 layout (40-byte skinned vertex stride)"),
]

VWM_VERSION_ITEMS: list[tuple[int, str, str]] = [
    (1, "v1 (Empire / Napoleon)", "VWM v1 — header magic/version, shader parameters, named parts, attachments section"),
    (0, "Headerless (v0)", "Headerless VWM v0 — no header or shader parameters; supports testdata / unitmodels variants"),
]

ANIM_VERSION_ITEMS: list[tuple[int, str, str]] = [
    (8, "v8 (3K / Troy / WH3)", ".anim v8 — Three Kingdoms, Troy, Warhammer III (per-bone rate parts)"),
    (7, "v7 (Warhammer / Thrones / Pharaoh)", ".anim v7 — Warhammer I/II, Thrones of Britannia, Pharaoh (static + dynamic frames)"),
    (6, "v6 (Attila / Rome 2)", ".anim v6 — Attila & Rome II compressed single-part animation"),
    (5, "v5 (Rome 2)", ".anim v5 — Rome II compressed UTF-8 animation"),
    (4, "v4 (Rome 2 early)", ".anim v4 — Early Rome II uncompressed float32 frames (UTF-16 strings)"),
    (1, "v1 (Shogun 2 / Napoleon / Empire)", ".anim v1 — Shogun 2 / Napoleon / Empire headered uncompressed layout + event block"),
    (0, "Headerless v0 (Shogun 2 / Empire / Napoleon)", ".anim v0 — Headerless Shogun 2 / Empire / Napoleon layout (written only for headerless assets)"),
]

ANIM_HEADER_TYPE_ITEMS: list[tuple[int, str, str]] = [
    (0, "Type 0", "Header type 0 (commonly used for character / static skeleton clips)"),
    (1, "Type 1", "Header type 1 (standard animated clip header type)"),
]

VERTEX_FORMAT_ITEMS = [
    ("AUTO", "Auto", "Static if the mesh has no bone weights, otherwise Cinematic (4 influences)"),
    ("STATIC", "Static", "No bone weights (buildings, props). 2 UV channels"),
    ("WEIGHTED", "Weighted", "2 bone influences per vertex"),
    ("CINEMATIC", "Cinematic", "4 bone influences per vertex"),
    ("POSITION16", "Position (float)", "Four float32 - position only, used by decals (16 bytes)"),
    ("POSITION_HALF", "Position (half)", "A half4 position and nothing else, under a terrain tile (8 bytes)"),
    ("POSITION_UV", "Position+UV", "Position and one UV, no tangent frame (12 bytes; used by Attila / Rome II tree billboards mat 89 with declared format 7)"),
    ("GRASS", "Grass", "Attila / Rome II battle grass (mat 69): half4 pos, float2 UV, BGRA lighting normal, face normal & wind-alpha colour (28 bytes)"),
    ("TREE_BILLBOARD", "Tree Billboard (28B)", "Position, normal and UV as halves, plus four unused (28 bytes)"),
    ("VEGETATION", "Vegetation (60B)", "Attila / Rome II trees & shrubs (mat 74/75): float16 dual bone positions, TBN, UV, blend weights/bone IDs & RGBA wind-sway colour (60 bytes)"),
    ("SWAY", "Sway", "Wind-swayed props: half pos/normal/UV + colour alpha sway weight (20 bytes)"),
    ("COLLISION", "Collision", "Float32 position and normal, no UVs (24 bytes)"),
    ("S2_POSITION_UV", "Shogun 2 Position+UV", "Position and one UV only, no tangent frame (12 bytes)"),
    ("S2_STATIC", "Shogun 2 Static", "Like Static with a single UV channel (28 bytes)"),
    ("S2_STATIC_FLOAT", "Shogun 2 Static (float)", "Static with full float32 positions and UVs (44 bytes)"),
    ("S2_BOW_WAVE", "Shogun 2 Bow Wave", "Ship bow wave layout (24 bytes)"),
    ("S2_GRASS", "Shogun 2 Grass", "Shogun 2 ground-clutter grass (material_type=3): half4 pos, float2 UV, BGRA lighting normal, face normal & wind-alpha colour (28 bytes)"),
    ("S2_TREE_V3", "Shogun 2 Tree (v3, 60B)", "Shogun 2 tree branch (43) / leaf canopy (44): float16 dual bone positions, TBN, UV, blend weights & wind-alpha colour (60 bytes)"),
    ("S2_TREE_LEGACY", "Shogun 2 Tree Legacy (52B)", "Shogun 2 legacy .tree_mesh, shrub, or burned decal (19/20/7): float16 position, TBN, UV, weights & wind-alpha colour (52 bytes)"),
    ("S2_TREE_BILLBOARD", "Shogun 2 Tree Billboard (28B)", "Shogun 2 distant tree 4-strip billboard atlas (matType 8): float16 position, camera-space normal, UV & colour (28 bytes)"),
    (VMPF_SKINNED, "VMPF Skinned", "Shogun 2 unit part skinned to up to 2 skeleton bones (vertices stored bone-local)"),
    (VMPF_RIGID, "VMPF Rigid", "Shogun 2 rigid/named variant part (64-byte unskinned vertex)"),
]

FIELD_TOOLTIPS: dict[str, str] = {
    "auto_unit_scale": (
        "Automatically convert between Total War game metres and the active 3ds Max System Units "
        "(e.g. Inches: 1 m = 39.3701 units). Turn off for raw 1:1 file units."
    ),
    "global_scale": (
        "Extra manual scale multiplier stacked on top of automatic unit conversion "
        "(keep at 1.0 unless intentionally rescaling assets)."
    ),
    "container": "Target Total War file container format when exporting or editing metadata for this asset.",
    "version": "Binary format version written when exporting this asset container.",
    "skeleton_name": (
        "Name of the matching game skeleton (for example 'humanoid01', 'man_shogun', or 'tree' for Attila trees); "
        "written into the file header/trailer so the engine can bind or animate the mesh."
    ),
    "source": "Choose whether to export the RMV2 root helper containing the selection, or only the selected meshes.",
    "import_lods": "Import all LOD levels from the file or only LOD0 (highest detail).",
    "attach_skeleton": "Automatically bind imported meshes to an existing Total War skeleton in the scene or selection.",
    "build_materials": (
        "Create viewport preview materials wired to resolved DDS textures on disk "
        "(creates Standard (Legacy) materials when the active 3ds Max renderer is "
        "Scanline, or PhysicalMaterial otherwise)."
    ),
    "texture_root": "Root folder (typically an extracted 'data/' directory) searched when resolving relative texture paths.",
    "create_attach_empties": "Create Point helpers for attachment points embedded in RMV2 weighted materials.",
    "create_smoothing_groups": (
        "Compute and assign 32-bit 3ds Max smoothing groups from imported normals "
        "(matching across split UV seams, separating hard edges, and falling back to "
        "geometric dihedral angles when a vertex format has no normals)."
    ),
    "import_explicit_normals": (
        "Bake imported vertex normals onto the Editable_Mesh via Edit_Normals / "
        "MeshNormalSpec alongside smoothing groups to preserve exact game shading."
    ),
    "import_as_editable_poly": (
        "Convert imported meshes from Editable Mesh to Editable Poly after applying "
        "smoothing groups and explicit vertex normals."
    ),
    "create_helpers": (
        "Create Root and LOD Dummy helper objects and per-LOD layers. Disable to import "
        "only meshes/polys directly onto the active layer (or into separate per-file layers "
        "when importing multiple files)."
    ),
    "combine_lod_subobjects": (
        "When Helper hierarchy creation is disabled, combine all subobjects of each LOD into "
        "one Editable Mesh / Editable Poly named '<filename>_lod01', '<filename>_lod02', ... "
        "with ascending Material IDs per element and a Multi/Sub-Object material. Multi-part "
        "building pieces (e.g. piece01a, piece01b) always receive ascending Material IDs and "
        "a shared Multi/Sub-Object material even when imported as separate objects."
    ),
    "high_precision": "Encode UV coordinates and weighted normals at higher float precision on export (RMV2 v6+).",
    "auto_lods": "Automatically decimate LOD0 into coarse LOD levels during export using the Model Root's LOD rules.",
    "auto_lod_count": "Number of LOD levels to generate when Auto-Generate LODs is enabled.",
    "write_attach_points": "Include attachment points stored on the model root when exporting RMV2 weighted materials.",
    "write_tree_collision": (
        "Write companion <name>.rigid_model_v2.collision (CLSN v1) alongside exported "
        "Shogun 2 tree files when tree collision data is configured on the Model Root."
    ),
    "tree_collision_enabled": (
        "Enable companion 48-byte .rigid_model_v2.collision (CLSN v1) cylindrical trunk "
        "collider export for this Shogun 2 tree Root helper."
    ),
    "tree_collision_center": (
        "Cylindrical trunk collider center (cx, cy, cz) in Total War game metres (Y-up)."
    ),
    "tree_collision_radius": (
        "Cylindrical trunk collision radius in Total War game metres."
    ),
    "s2_bone1_pivot": (
        "Shogun 2 tree Bone 1 upper-trunk/canopy pivot offset (M1 translation in game metres, Y-up) "
        "stored inside branch (43/19) and leaf (44/20) material headers."
    ),
    "import_tech_cs2_vfx": (
        "Also create 3ds Max Point helpers under a TechVFX group for fire/smoke emitters "
        "loaded from a companion <stem>_tech.cs2.parsed file (Attila / Rome II vegetation)."
    ),
    "write_tech_cs2": (
        "Write companion <stem>_tech.cs2.parsed (lowest 3D LOD collision hull + fire VFX emitters) "
        "alongside exported Attila / Rome II vegetation RMV2 files when enabled on the Model Root."
    ),
    "tech_cs2_enabled": (
        "Enable companion <stem>_tech.cs2.parsed export for this Attila / Rome II vegetation Root helper."
    ),
    "tech_cs2_spawn_vfx": (
        "Spawn or select 3ds Max Point helpers under TechVFX so you can move/edit fire VFX emitters in the viewport."
    ),
    "tech_cs2_auto_vfx": (
        "Auto-generate 2 default fire/smoke VFX emitters placed inside the tree's 3D bounding box."
    ),
    "attila_billboard_generate": (
        "Generate or update a vanilla-spec 4-vertex Attila distant billboard quad (mat 89, declared VF 7, "
        "u in [0, 0.25]) on the furthest LOD from the 3D LODs' bounding cylinder."
    ),
    "attila_tint_colours": (
        "Three per-instance RGB tint palette colours stored in WeightedMaterial vec4_params indices 1, 2, 3 "
        "(read by Attila tree, tree_leaf, and tree_billboard_material shaders)."
    ),
    "attila_bone1_offset": (
        "Attila / Rome II tree Bone 1 fall-pivot offset (dx, dy, dz in game metres, Y-up) encoded between "
        "pos0 and pos1 in the 60-byte VEGETATION vertex buffer."
    ),
    "attila_veg_preset": (
        "Apply standard Attila / Rome II vegetation settings (material ID, vertex format, shader, texture slots, "
        "and default tint colours) to the selected mesh(es)."
    ),
    "tree_meta_coll_center": (
        "Tree collision center (CollX, CollY, CollZ in metres, Y-up) from battleterrain/vegetation/trees/tree_metadata.txt."
    ),
    "tree_meta_coll_height": (
        "Tree collision cylinder height (CollHeight in metres) for tree_metadata.txt."
    ),
    "tree_meta_coll_radius": (
        "Tree collision cylinder radius (CollRadius in metres) for tree_metadata.txt."
    ),
    "tree_meta_burnable": (
        "Whether this tree can catch fire in battle (Burnable column in tree_metadata.txt)."
    ),
    "tree_meta_copy_row": (
        "Copy the formatted tab-separated tree_metadata.txt row for this tree to the clipboard."
    ),
    "anim_mode": "Choose between auto-detecting skeleton vs. animation, creating a new skeleton hierarchy, or applying keys to an existing skeleton.",
    "anim_export_mode": "Export the full timeline animation frame range, or export a 2-frame static bind pose matching CA skeleton files.",
    "anim_import_animation": "Also key animation frames on frame 0+ when importing a file detected as a bind-pose skeleton.",
    "anim_attach_meshes": "Bind selected or root-owned meshes (Skin weights / rigid bone parenting) onto the imported skeleton.",
    "anim_version": "Binary .anim version to export (v4-v8 modern; v1 Shogun 2 / Napoleon / Empire; v0 headerless).",
    "anim_fps": "Playback frame rate (Hz) embedded in the .anim file header.",
    "anim_header_type": "Integer type flag stored in modern .anim headers (0 or 1).",
    "anim_flags": "Comma-separated animation flags written into .anim v7+ headers.",
    "anim_frame_start": "First timeline frame to sample when exporting Animation mode.",
    "anim_frame_end": "Last timeline frame to sample when exporting Animation mode.",
    "model_name": "Part/mesh name written inside the RMV2 material header (up to 31 characters).",
    "vertex_format": "Vertex buffer layout and bone influence count for this mesh.",
    "material_id": (
        "CA ModelMaterialEnum shader/material identifier (RMV2 v5+ weighted materials such as "
        "'tree (74)', 'tree_leaf (75)', 'tree_billboard_material (89)', 'grass (69)', "
        "or Shogun 2 materials such as 'shogun2_grass (3)', 'shogun2_tree_branch (43)', "
        "'shogun2_tree_leaf (44)', 'shogun2_tree_billboard (8)', 'shogun2_tree_branch_legacy (19)', "
        "'shogun2_tree_leaf_legacy (20)', 'shogun2_tree_decal (7)')."
    ),
    "material_id_raw": "Numeric ModelMaterialEnum value used when Material ID is set to Other (raw id).",
    "alpha_mode": "Alpha blending/cutout int parameter (INT_PARAM_ALPHA) written on RMV2 v5+ weighted materials.",
    "render_flag": "Per-model bitmask / render flags stored in the RMV2 common header.",
    "shader_name": "Engine shader name referenced by RMV2 v6+ and Shogun 2 v2/v3 materials.",
    "texture_directory": "Texture directory prefix stored on RMV2 v5+ weighted materials.",
    "filters": "Visibility/campaign filter string stored in the RMV2 material header.",
    "matrix_index": "Single bone index a rigid piece moves with (-1 if unattached or skinned via weights).",
    "parent_matrix_index": "Optional parent bone/matrix index in RMV2 v5+ materials (-1 if none).",
    "textures": (
        "Texture paths written into the material's texture slots "
        "(Shogun 2 grass and trees use the base stem without _<season>_diffuse.dds or _normal.dds, "
        "e.g. 'battleterrain/vegetation/climate/japan_lowland/trees/oak')."
    ),
    "shader_params": "Named float and vec4 material shader parameters (used by ARM v4+, Rigid v4+, VMPF, and VWM v1).",
    "material_names": "Material set names stored in VMPF trailers (v3) or per-part headers (VMPF Rigid).",
    "has_attachment": "Write the optional trailing attachment point transform block on VMPF export.",
    "copy_settings": "Copy RMV2/ARM/VMPF/VWM mesh settings from the primary selected mesh to all other selected meshes.",
    "arm_use_bone_world": "Bake rigid meshes around their attached bone's transform on ARM export instead of assuming identity.",
    "arm_use_custom_bbox": "Write explicit scene bounding box coordinates into static .rigid_model footers instead of auto-computing.",
    "vmpf_import_skeleton": "Path to a matching .anim skeleton file so VMPF bone-local vertices skin accurately on import.",
    "vwm_import_lod_mode": "Merge accompanying _lod1/_lod2/... files found beside the chosen VWM, or import only this file.",
    "vwm_hide_variants": "Hide alternate numbered body/equipment variants after import so only the first variant per slot is visible.",
    "vwm_skeleton_path": "Path to the unit's .anim skeleton (required to skin VWM bone-local vertices).",
    "vwm_split_lods": "Write separate _lod0/_lod1/... .variant_weighted_mesh files when exporting multiple LOD helpers.",
    "rma_import_skeleton": "Also build or reuse the embedded headerless .anim skeleton/animation from the .rigid_model_animation file.",
    "rma_anim_path": "Optional external .anim path whose animation frames replace the embedded clip on RMA export.",
}

VERTEX_FORMAT_TO_INT = {
    "STATIC": rf.VF_STATIC,
    "WEIGHTED": rf.VF_WEIGHTED,
    "CINEMATIC": rf.VF_CINEMATIC,
    "POSITION16": rf.VF_POSITION16,
    "POSITION_HALF": rf.VF_POSITION_HALF,
    "POSITION_UV": rf.VF_POSITION_UV,
    "GRASS": rf.VF_GRASS,
    "TREE_BILLBOARD": rf.VF_TREE_BILLBOARD,
    "VEGETATION": rf.VF_VEGETATION,
    "SWAY": rf.VF_SWAY,
    "COLLISION": rf.VF_COLLISION,
    "S2_POSITION_UV": rf.VF_S2_POSITION_UV,
    "S2_STATIC": rf.VF_S2_STATIC_NO_UV2,
    "S2_STATIC_FLOAT": rf.VF_S2_STATIC_FLOAT,
    "S2_BOW_WAVE": rf.VF_S2_BOW_WAVE,
    "S2_GRASS": rf.VF_S2_GRASS,
    "S2_TREE_V3": rf.VF_S2_TREE_V3,
    "S2_TREE_LEGACY": rf.VF_S2_TREE_LEGACY,
    "S2_TREE_BILLBOARD": rf.VF_S2_TREE_BILLBOARD,
}
VERTEX_FORMAT_FROM_INT = {v: k for k, v in VERTEX_FORMAT_TO_INT.items()}


def _build_material_id_items() -> list[tuple[str, str, str]]:
    items = [
        ("AUTO", "Auto", "default_type for static meshes, weighted for skinned ones"),
    ]
    for mat_id in sorted(rf.MATERIAL_NAMES):
        name = rf.MATERIAL_NAMES[mat_id]
        items.append((name, f"{name} ({mat_id})", f"ModelMaterialEnum value {mat_id}"))
    items.append(("OTHER", "Other (raw id)", "Unknown material id, uses 'Raw Material Id'"))
    return items


def _build_texture_type_items() -> list[tuple[str, str, str]]:
    items = []
    for ttype in sorted(rf.TEXTURE_TYPE_NAMES):
        name = rf.TEXTURE_TYPE_NAMES[ttype]
        items.append((name, f"{name} ({ttype})", f"TextureType value {ttype}"))
    items.append(("OTHER", "Other (raw id)", "Unknown texture type, uses 'Raw Type'"))
    return items


MATERIAL_ID_ITEMS = _build_material_id_items()
TEXTURE_TYPE_ITEMS = _build_texture_type_items()

DEFAULT_TEXTURES: dict[int, str] = {
    27: "commontextures/default_base_colour.dds",   # BaseColour
    29: "commontextures/default_material_map.dds",  # MaterialMap
    1: "commontextures/default_normal.dds",          # Normal
    3: "commontextures/test_mask.dds",               # Mask
}

ALPHA_MODE_ITEMS = [
    ("NONE", "Not Set", "Do not write an alpha parameter"),
    ("OPAQUE", "Opaque", "Alpha int param = 0"),
    ("TRANSPARENT", "Alpha Blend/Test", "Alpha int param = 1"),
]

_TEXTURE_NAME_TO_INT = {name: tid for tid, name in rf.TEXTURE_TYPE_NAMES.items()}

_CAMERA_DISTANCES_PRE_V7 = (100.0, 200.0, 400.0, 500.0)
_CAMERA_DISTANCES_V7 = (100.0, 200.0, 400.0)
_FAR_CUTOFF_V7 = 10000.0


def default_camera_distance(index: int, version: int = 8, count: int = 4) -> float:
    """Default LOD switch distance matching Total War vanilla ladders."""
    if version >= 7:
        if index >= count - 1:
            return _FAR_CUTOFF_V7
        table = _CAMERA_DISTANCES_V7
    else:
        table = _CAMERA_DISTANCES_PRE_V7
    if index < len(table):
        return table[index]
    return table[-1] * (2 ** (index - len(table) + 1))


class _JsonMixin:
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)  # type: ignore[arg-type]

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, raw: str) -> Self:
        return cls.from_dict(json.loads(raw))  # type: ignore[attr-defined]


@dataclass
class TextureSlot(_JsonMixin):
    texture_type: str = "BaseColour"
    raw_type: int = 0
    path: str = ""

    def type_as_int(self) -> int:
        if self.texture_type == "OTHER":
            return int(self.raw_type)
        return int(_TEXTURE_NAME_TO_INT.get(self.texture_type, self.raw_type))

    def set_type_from_int(self, value: int) -> None:
        val = int(value)
        if val in rf.TEXTURE_TYPE_NAMES:
            self.texture_type = rf.TEXTURE_TYPE_NAMES[val]
            self.raw_type = val
        else:
            self.texture_type = "OTHER"
            self.raw_type = val

    @classmethod
    def from_int(cls, value: int, path: str = "") -> TextureSlot:
        slot = cls(path=path)
        slot.set_type_from_int(value)
        return slot

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TextureSlot:
        return cls(
            texture_type=str(data.get("texture_type", "BaseColour")),
            raw_type=int(data.get("raw_type", 0)),
            path=str(data.get("path", "")),
        )


@dataclass
class AttachPointData(_JsonMixin):
    name: str = ""
    bone_index: int = 0
    matrix: list[float] = field(default_factory=lambda: list(rf.IDENTITY_3X4))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AttachPointData:
        raw_mat = list(data.get("matrix", rf.IDENTITY_3X4))
        if len(raw_mat) != 12:
            raw_mat = list(rf.IDENTITY_3X4)
        return cls(
            name=str(data.get("name", "")),
            bone_index=int(data.get("bone_index", 0)),
            matrix=[float(v) for v in raw_mat],
        )


@dataclass
class LodOverrideData(_JsonMixin):
    vertex_format: str = "AUTO"
    decimate_ratio: float = 1.0
    camera_distance: float = 40.0
    quality_level: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LodOverrideData:
        return cls(
            vertex_format=str(data.get("vertex_format", "AUTO")),
            decimate_ratio=float(data.get("decimate_ratio", 1.0)),
            camera_distance=float(data.get("camera_distance", 40.0)),
            quality_level=int(data.get("quality_level", 0)),
        )


@dataclass
class ShaderParam(_JsonMixin):
    name: str = ""
    kind: str = "FLOAT"  # "FLOAT" or "VEC4"
    float_value: float = 0.0
    vec4_value: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0])

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShaderParam:
        raw_v = list(data.get("vec4_value", [1.0, 1.0, 1.0, 1.0]))
        if len(raw_v) != 4:
            raw_v = [1.0, 1.0, 1.0, 1.0]
        kind = str(data.get("kind", "FLOAT")).upper()
        if kind not in ("FLOAT", "VEC4"):
            kind = "FLOAT"
        return cls(
            name=str(data.get("name", "")),
            kind=kind,
            float_value=float(data.get("float_value", 0.0)),
            vec4_value=[float(v) for v in raw_v],
        )


def _float_vec3(raw: Any, default: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> list[float]:
    if not isinstance(raw, (list, tuple)) or len(raw) < 3:
        return [float(v) for v in default]
    try:
        return [float(raw[0]), float(raw[1]), float(raw[2])]
    except (TypeError, ValueError):
        return [float(v) for v in default]


def _sanitize_vfx_emitters(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    ident = [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
    for item in raw:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "action_vfx_fire_smoke_small_loop") or "action_vfx_fire_smoke_small_loop")
        mat = item.get("matrix")
        if isinstance(mat, (list, tuple)) and len(mat) == 16:
            try:
                matrix = [float(v) for v in mat]
            except (TypeError, ValueError):
                matrix = list(ident)
        else:
            matrix = list(ident)
        out.append({"name": name, "matrix": matrix})
    return out


@dataclass
class RootSettings(_JsonMixin):
    is_rmv2_root: bool = True
    container: str = "RMV2"
    version: int = 8
    arm_version: int = 5
    vmpf_version: int = 3
    vwm_version: int = 1
    skeleton_name: str = ""
    attach_points: list[AttachPointData] = field(default_factory=list)
    lod_overrides: list[LodOverrideData] = field(default_factory=list)
    shader_params: list[ShaderParam] = field(default_factory=list)
    shader_params_initialized: bool = False
    material_names: list[str] = field(default_factory=list)
    has_attachment: bool = False
    has_tree_collision: bool = False
    tree_collision_center: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    tree_collision_radius: float = 0.25
    tree_collision_bbox_min: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    tree_collision_bbox_max: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    has_tech_cs2: bool = False
    tech_cs2_vfx_emitters: list[dict[str, Any]] = field(default_factory=list)
    tree_meta_coll_center: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    tree_meta_coll_height: float = 0.0
    tree_meta_coll_radius: float = 0.0
    tree_meta_burnable: bool = True
    node_kind: str = "ROOT"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RootSettings:
        return cls(
            is_rmv2_root=bool(data.get("is_rmv2_root", True)),
            container=str(data.get("container", "RMV2")),
            version=int(data.get("version", 8)),
            arm_version=int(data.get("arm_version", 5)),
            vmpf_version=int(data.get("vmpf_version", 3)),
            vwm_version=int(data.get("vwm_version", 1)),
            skeleton_name=str(data.get("skeleton_name", "")),
            attach_points=[
                AttachPointData.from_dict(ap)
                for ap in data.get("attach_points", [])
            ],
            lod_overrides=[
                LodOverrideData.from_dict(ov)
                for ov in data.get("lod_overrides", [])
            ],
            shader_params=[
                ShaderParam.from_dict(p)
                for p in data.get("shader_params", [])
            ],
            shader_params_initialized=bool(data.get("shader_params_initialized", False)),
            material_names=[str(m) for m in data.get("material_names", [])],
            has_attachment=bool(data.get("has_attachment", False)),
            has_tree_collision=bool(data.get("has_tree_collision", False)),
            tree_collision_center=_float_vec3(data.get("tree_collision_center")),
            tree_collision_radius=float(data.get("tree_collision_radius", 0.25)),
            tree_collision_bbox_min=_float_vec3(data.get("tree_collision_bbox_min")),
            tree_collision_bbox_max=_float_vec3(data.get("tree_collision_bbox_max")),
            has_tech_cs2=bool(data.get("has_tech_cs2", False)),
            tech_cs2_vfx_emitters=_sanitize_vfx_emitters(data.get("tech_cs2_vfx_emitters")),
            tree_meta_coll_center=_float_vec3(data.get("tree_meta_coll_center")),
            tree_meta_coll_height=float(data.get("tree_meta_coll_height", 0.0)),
            tree_meta_coll_radius=float(data.get("tree_meta_coll_radius", 0.0)),
            tree_meta_burnable=bool(data.get("tree_meta_burnable", True)),
            node_kind=str(data.get("node_kind", "ROOT")),
        )


@dataclass
class LodSettings(_JsonMixin):
    is_rmv2_lod: bool = True
    lod_level: int = 0
    camera_distance: float = 100.0
    quality_level: int = 0
    lod_values_set: bool = False
    node_kind: str = "LOD"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LodSettings:
        return cls(
            is_rmv2_lod=bool(data.get("is_rmv2_lod", True)),
            lod_level=int(data.get("lod_level", 0)),
            camera_distance=float(data.get("camera_distance", 100.0)),
            quality_level=int(data.get("quality_level", 0)),
            lod_values_set=bool(data.get("lod_values_set", False)),
            node_kind=str(data.get("node_kind", "LOD")),
        )


@dataclass
class MeshSettings(_JsonMixin):
    model_name: str = ""
    vertex_format: str = "AUTO"
    material_id: str = "AUTO"
    material_id_raw: int = 68
    alpha_mode: str = "OPAQUE"
    render_flag: int = 0
    shader_name: str = rf.DEFAULT_SHADER_NAME
    texture_directory: str = ""
    filters: str = ""
    matrix_index: int = -1
    parent_matrix_index: int = -1
    textures: list[TextureSlot] = field(default_factory=list)
    textures_initialized: bool = False
    shader_params: list[ShaderParam] = field(default_factory=list)
    shader_params_initialized: bool = False
    material_names: list[str] = field(default_factory=list)
    extra_json: str = ""
    rigid_bone_attached: bool = False
    assigned_lod_name: str = ""
    node_kind: str = "MESH"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MeshSettings:
        return cls(
            model_name=str(data.get("model_name", "")),
            vertex_format=str(data.get("vertex_format", "AUTO")),
            material_id=str(data.get("material_id", "AUTO")),
            material_id_raw=int(data.get("material_id_raw", 68)),
            alpha_mode=str(data.get("alpha_mode", "OPAQUE")),
            render_flag=int(data.get("render_flag", 0)),
            shader_name=str(data.get("shader_name", rf.DEFAULT_SHADER_NAME)),
            texture_directory=str(data.get("texture_directory", "")),
            filters=str(data.get("filters", "")),
            matrix_index=int(data.get("matrix_index", -1)),
            parent_matrix_index=int(data.get("parent_matrix_index", -1)),
            textures=[TextureSlot.from_dict(t) for t in data.get("textures", [])],
            textures_initialized=bool(data.get("textures_initialized", False)),
            shader_params=[ShaderParam.from_dict(p) for p in data.get("shader_params", [])],
            shader_params_initialized=bool(data.get("shader_params_initialized", False)),
            material_names=[str(m) for m in data.get("material_names", [])],
            extra_json=str(data.get("extra_json", "")),
            rigid_bone_attached=bool(data.get("rigid_bone_attached", False)),
            assigned_lod_name=str(data.get("assigned_lod_name", "")),
            node_kind=str(data.get("node_kind", "MESH")),
        )


@dataclass
class SkeletonSettings(_JsonMixin):
    is_rmv2_skeleton: bool = True
    is_cloth_skeleton: bool = False
    skeleton_name: str = ""
    anim_version: int = 7
    anim_fps: float = 20.0
    anim_header_type: int = 1
    flags: str = ""
    has_event_block: bool = False
    extra_event_blocks_json: str = ""
    events_json: str = ""
    node_kind: str = "SKELETON"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SkeletonSettings:
        return cls(
            is_rmv2_skeleton=bool(data.get("is_rmv2_skeleton", True)),
            is_cloth_skeleton=bool(data.get("is_cloth_skeleton", False)),
            skeleton_name=str(data.get("skeleton_name", "")),
            anim_version=int(data.get("anim_version", 7)),
            anim_fps=float(data.get("anim_fps", 20.0)),
            anim_header_type=int(data.get("anim_header_type", 1)),
            flags=str(data.get("flags", "")),
            has_event_block=bool(data.get("has_event_block", False)),
            extra_event_blocks_json=str(data.get("extra_event_blocks_json", "")),
            events_json=str(data.get("events_json", "")),
            node_kind=str(data.get("node_kind", "SKELETON")),
        )


@dataclass
class BoneMetadata(_JsonMixin):
    bone_index: int = 0
    original_name: str = ""
    node_kind: str = "BONE"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BoneMetadata:
        return cls(
            bone_index=int(data.get("bone_index", 0)),
            original_name=str(data.get("original_name", "")),
            node_kind=str(data.get("node_kind", "BONE")),
        )


def default_lod_overrides(
    version: int,
    rigged: bool,
    container: str = "RMV2",
) -> list[LodOverrideData]:
    """Build 4 default auto-LOD override rows matching Blender's export modules."""
    c = str(container or "RMV2").upper()
    if c == "VMPF":
        formats = [VMPF_SKINNED if rigged else VMPF_RIGID] * 4
    elif version in rf.SHOGUN2_VERSIONS:
        formats = ["S2_STATIC"] * 4
    else:
        formats = (
            ["CINEMATIC", "CINEMATIC", "WEIGHTED", "WEIGHTED"]
            if rigged
            else ["STATIC"] * 4
        )
    rows: list[LodOverrideData] = []
    for level in range(4):
        rows.append(
            LodOverrideData(
                vertex_format=formats[level],
                decimate_ratio=1.0 if level == 0 else 0.5 ** level,
                camera_distance=default_camera_distance(level, version, 4),
                quality_level=max(0, 2 - level) if version >= 7 else 0,
            )
        )
    return rows


def active_version(rs: RootSettings | None) -> int:
    """Return the active version integer for `rs.container` (handling version 0 safely)."""
    if rs is None:
        return 8
    c = str(rs.container or "RMV2").upper()
    if c in ("ARM", "RIGID", "WINDOWS"):
        return int(rs.arm_version)
    if c == "VMPF":
        return int(rs.vmpf_version)
    if c == "VWM":
        return int(rs.vwm_version)
    return int(rs.version)


def set_active_version(rs: RootSettings, version: int) -> None:
    """Set the version integer on `rs` corresponding to `rs.container`."""
    c = str(rs.container or "RMV2").upper()
    v = int(version)
    if c in ("ARM", "RIGID", "WINDOWS"):
        rs.arm_version = v
    elif c == "VMPF":
        rs.vmpf_version = v
    elif c == "VWM":
        rs.vwm_version = v
    else:
        rs.version = v


def version_items_for_container(container: str) -> list[tuple[int, str, str]]:
    """Return `(version, label, tooltip)` items for `container`."""
    c = str(container or "RMV2").upper()
    if c in ("ARM", "RIGID"):
        return ARM_VERSION_ITEMS
    if c == "WINDOWS":
        return WINDOWS_VERSION_ITEMS
    if c == "VMPF":
        return VMPF_VERSION_ITEMS
    if c == "VWM":
        return VWM_VERSION_ITEMS
    return RMV2_VERSION_ITEMS


def params_to_tw(
    params: list[ShaderParam],
) -> tuple[list[tuple[str, float]], list[tuple[str, tuple[float, float, float, float]]]]:
    """Split `ShaderParam` entries into `(float_params, vec4_params)` tuples."""
    floats: list[tuple[str, float]] = []
    vec4s: list[tuple[str, tuple[float, float, float, float]]] = []
    for p in params:
        name = str(p.name)
        if not name:
            continue
        if p.kind.upper() == "VEC4":
            vals = list(p.vec4_value)[:4]
            vals += [0.0] * (4 - len(vals))
            vec4s.append((name, (float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]))))
        else:
            floats.append((name, float(p.float_value)))
    return floats, vec4s


def params_from_tw(
    float_params: list[tuple[str, float]],
    vec4_params: list[tuple[str, tuple[float, float, float, float]]],
) -> list[ShaderParam]:
    """Combine binary float and vec4 parameter lists into `ShaderParam` dataclasses."""
    out = [
        ShaderParam(name=str(name), kind="FLOAT", float_value=float(val))
        for name, val in float_params
    ]
    for name, val in vec4_params:
        vec = [float(v) for v in val][:4]
        vec += [0.0] * (4 - len(vec))
        out.append(ShaderParam(name=str(name), kind="VEC4", vec4_value=vec))
    return out


def ensure_default_params(settings: RootSettings | MeshSettings) -> None:
    """Populate vanilla default float/vec4 shader params once for uninitialized assets."""
    if settings.shader_params_initialized:
        return
    if not settings.shader_params:
        from tw_formats import arm_format as armf

        floats, vec4s = armf.default_params()
        settings.shader_params = params_from_tw(floats, vec4s)
    settings.shader_params_initialized = True


def resolved_shogun2_material_id(settings: MeshSettings | None) -> int | None:
    """Resolve explicit Shogun 2 grass/tree material ID or infer from S2 vertex format."""
    if settings is None:
        return None
    if settings.material_id == "OTHER":
        return int(settings.material_id_raw)
    if settings.material_id != "AUTO" and settings.material_id in rf.MATERIAL_IDS:
        return int(rf.MATERIAL_IDS[settings.material_id])
    return {
        "S2_GRASS": rf.MAT_S2_GRASS,
        "S2_TREE_V3": rf.MAT_S2_TREE_BRANCH,
        "S2_TREE_LEGACY": rf.MAT_S2_TREE_BRANCH_LEGACY,
        "S2_TREE_BILLBOARD": rf.MAT_S2_TREE_BILLBOARD,
    }.get(settings.vertex_format)


def is_shogun2_grass_settings(settings: MeshSettings | None) -> bool:
    """Return True when `settings` configures a Shogun 2 grass shader/vertex layout."""
    if settings is None:
        return False
    if settings.material_id == "shogun2_grass":
        return True
    if settings.material_id == "OTHER" and int(settings.material_id_raw) == rf.MAT_S2_GRASS:
        return True
    return settings.vertex_format == "S2_GRASS"


def is_shogun2_vegetation_settings(settings: MeshSettings | None) -> bool:
    """Return True when `settings` configures a Shogun 2 tree, shrub, prop, decal, or billboard."""
    if settings is None:
        return False
    mid = resolved_shogun2_material_id(settings)
    if mid is not None and mid in rf.S2_TREE_MATERIAL_IDS:
        return True
    return settings.vertex_format in ("S2_TREE_V3", "S2_TREE_LEGACY", "S2_TREE_BILLBOARD")


DEFAULT_ATTILA_TINTS: tuple[tuple[float, float, float, float], ...] = (
    (1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0),
)


def resolved_attila_material_id(settings: MeshSettings | None) -> int | None:
    """Resolve explicit Attila / Rome II vegetation/grass material ID or infer from vertex format."""
    if settings is None:
        return None
    if settings.material_id == "OTHER":
        mid = int(settings.material_id_raw)
        return mid if mid in rf.ATTILA_VEG_MATERIAL_IDS else None
    if settings.material_id != "AUTO" and settings.material_id in rf.MATERIAL_IDS:
        mid = int(rf.MATERIAL_IDS[settings.material_id])
        return mid if mid in rf.ATTILA_VEG_MATERIAL_IDS else None
    return {
        "VEGETATION": rf.MAT_TREE,
        "GRASS": rf.MAT_GRASS,
    }.get(settings.vertex_format)


def is_attila_veg_tree_settings(settings: MeshSettings | None) -> bool:
    """Return True when `settings` configures an Attila / Rome II tree or shrub (mat 74/75 or VF_VEGETATION)."""
    if settings is None:
        return False
    mid = resolved_attila_material_id(settings)
    if mid in rf.ATTILA_VEG_TREE_MATERIAL_IDS:
        return True
    return settings.vertex_format == "VEGETATION"


def is_attila_grass_settings(settings: MeshSettings | None) -> bool:
    """Return True when `settings` configures Attila / Rome II battle grass (mat 69 or VF_GRASS)."""
    if settings is None:
        return False
    mid = resolved_attila_material_id(settings)
    if mid == rf.MAT_GRASS:
        return True
    return settings.vertex_format == "GRASS"


def is_attila_billboard_settings(settings: MeshSettings | None) -> bool:
    """Return True when `settings` configures an Attila / Rome II distant tree billboard (mat 89)."""
    if settings is None:
        return False
    return resolved_attila_material_id(settings) == rf.MAT_TREE_BILLBOARD


def is_attila_tint_settings(settings: MeshSettings | None) -> bool:
    """Return True when `settings` uses Attila vegetation tint vec4_params (mat 74, 75, or 89)."""
    if settings is None:
        return False
    mid = resolved_attila_material_id(settings)
    if mid in rf.ATTILA_VEG_TINT_MATERIAL_IDS:
        return True
    return settings.vertex_format == "VEGETATION"


def is_attila_vegetation_settings(settings: MeshSettings | None) -> bool:
    """Return True when `settings` configures any Attila / Rome II vegetation or battle grass mesh."""
    return (
        is_attila_veg_tree_settings(settings)
        or is_attila_billboard_settings(settings)
        or is_attila_grass_settings(settings)
    )


def _load_extra_dict(settings: MeshSettings) -> dict[str, Any]:
    if not settings.extra_json:
        return {}
    try:
        parsed = json.loads(settings.extra_json)
        return parsed if isinstance(parsed, dict) else {}
    except ValueError:
        return {}


def get_attila_tint_colours(settings: MeshSettings) -> list[list[float]]:
    """Read the 3 Attila vegetation tint palette RGBA colours (`vec4_params` indices 1, 2, 3)."""
    extra = _load_extra_dict(settings)
    raw_params = extra.get("vec4_params")
    by_idx: dict[int, list[float]] = {}
    if isinstance(raw_params, list):
        for entry in raw_params:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                try:
                    idx = int(entry[0])
                    vals = entry[1]
                    if isinstance(vals, (list, tuple)) and len(vals) >= 4:
                        by_idx[idx] = [float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])]
                except (TypeError, ValueError):
                    continue
    return [
        list(by_idx.get(i + 1, DEFAULT_ATTILA_TINTS[i]))
        for i in range(3)
    ]


def set_attila_tint_colours(
    settings: MeshSettings,
    tints: list[list[float]] | tuple[tuple[float, ...], ...],
) -> None:
    """Write the 3 Attila vegetation tint palette colours into `vec4_params` indices 1, 2, 3."""
    extra = _load_extra_dict(settings)
    raw_params = extra.get("vec4_params")
    other: list[list[Any]] = []
    if isinstance(raw_params, list):
        for entry in raw_params:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                try:
                    if int(entry[0]) in (1, 2, 3):
                        continue
                except (TypeError, ValueError):
                    pass
                other.append(list(entry))
    new_tints: list[list[Any]] = []
    for i in range(3):
        src = tints[i] if i < len(tints) else DEFAULT_ATTILA_TINTS[i]
        rgba = [float(src[c]) if c < len(src) else 1.0 for c in range(4)]
        new_tints.append([i + 1, rgba])
    extra["vec4_params"] = new_tints + other
    settings.extra_json = json.dumps(extra)


def get_attila_bone1_offset(settings: MeshSettings) -> list[float]:
    """Read Attila Bone 1 fall-pivot offset `(dx, dy, dz)` in game metres from `extra_json`."""
    extra = _load_extra_dict(settings)
    return _float_vec3(extra.get("attila_bone1_offset"), (0.0, 0.0, 0.0))


def set_attila_bone1_offset(
    settings: MeshSettings,
    offset: list[float] | tuple[float, float, float],
) -> None:
    """Persist Attila Bone 1 fall-pivot offset `(dx, dy, dz)` in game metres inside `extra_json`."""
    extra = _load_extra_dict(settings)
    vec = _float_vec3(list(offset), (0.0, 0.0, 0.0))
    if any(abs(v) > 1e-6 for v in vec):
        extra["attila_bone1_offset"] = vec
    else:
        extra.pop("attila_bone1_offset", None)
    settings.extra_json = json.dumps(extra) if extra else ""


def ensure_default_textures(settings: MeshSettings, container: str = "RMV2") -> None:
    """Populate missing core texture slots once for scratch/uninitialized meshes."""
    if settings.textures_initialized:
        return
    c = str(container or "RMV2").upper()
    if c in ("ARM", "RIGID", "WINDOWS"):
        arm_slot_ids = (
            rf.TEXTURE_TYPE_DIFFUSE,
            rf.TEXTURE_TYPE_NORMAL,
            12,  # Gloss
            rf.TEXTURE_TYPE_AMBIENT_OCCLUSION,
        )
        present = {slot.type_as_int() for slot in settings.textures}
        for tid in arm_slot_ids:
            if tid not in present:
                settings.textures.append(TextureSlot.from_int(tid, ""))
        settings.textures_initialized = True
        return
    if c == "RMV2":
        if is_shogun2_grass_settings(settings):
            present = {slot.type_as_int() for slot in settings.textures}
            if rf.TEXTURE_TYPE_DIFFUSE not in present:
                settings.textures.append(
                    TextureSlot.from_int(
                        rf.TEXTURE_TYPE_DIFFUSE,
                        "battleterrain/vegetation/climate/japan_deciduous/grass/grass",
                    )
                )
            settings.textures_initialized = True
            return
        if is_shogun2_vegetation_settings(settings):
            s2_mid = resolved_shogun2_material_id(settings)
            default_stem = (
                "battleterrain/vegetation/climate/japan_lowland/trees/oak_a_billboard"
                if s2_mid == rf.MAT_S2_TREE_BILLBOARD
                else "battleterrain/vegetation/climate/japan_lowland/trees/oak"
            )
            present = {slot.type_as_int() for slot in settings.textures}
            if rf.TEXTURE_TYPE_DIFFUSE not in present:
                settings.textures.append(
                    TextureSlot.from_int(rf.TEXTURE_TYPE_DIFFUSE, default_stem)
                )
            settings.textures_initialized = True
            return
        if is_attila_vegetation_settings(settings):
            att_mid = resolved_attila_material_id(settings)
            present = {slot.type_as_int() for slot in settings.textures}
            if att_mid == rf.MAT_TREE_BILLBOARD:
                defaults = (
                    (rf.TEXTURE_TYPE_DIFFUSE, "commontextures/default_grey.dds"),
                )
            elif att_mid == rf.MAT_GRASS:
                defaults = (
                    (rf.TEXTURE_TYPE_DIFFUSE, "battleterrain/grass/textures/grass_diffuse.dds"),
                    (11, "commontextures/test_gray.dds"),
                    (12, "commontextures/test_gloss_map.dds"),
                )
            else:
                defaults = (
                    (rf.TEXTURE_TYPE_DIFFUSE, "commontextures/default_grey.dds"),
                    (rf.TEXTURE_TYPE_NORMAL, "commontextures/default_normal.dds"),
                    (11, "commontextures/test_gray.dds"),
                    (12, "commontextures/test_gloss_map.dds"),
                )
            for tid, path in defaults:
                if tid not in present:
                    settings.textures.append(TextureSlot.from_int(tid, path))
            settings.textures_initialized = True
            return
    present = {slot.type_as_int() for slot in settings.textures}
    for ttype, path in DEFAULT_TEXTURES.items():
        if ttype not in present:
            settings.textures.append(TextureSlot.from_int(ttype, path))
    settings.textures_initialized = True


def _read_meta_dict(backend, node) -> dict[str, Any] | None:
    raw = backend.get_app_data(node, APP_DATA_SLOT_META)
    if not raw:
        return None
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except ValueError:
        return None


def read_node_kind(backend, node) -> str | None:
    data = _read_meta_dict(backend, node)
    if data is None:
        return None
    if data.get("is_rmv2_root"):
        return "ROOT"
    if data.get("is_rmv2_lod"):
        return "LOD"
    if data.get("is_rmv2_skeleton"):
        return "SKELETON"
    kind = data.get("node_kind")
    return str(kind) if kind else None


def read_root_settings(backend, node) -> RootSettings | None:
    data = _read_meta_dict(backend, node)
    if data is None or not data.get("is_rmv2_root"):
        return None
    return RootSettings.from_dict(data)


def write_root_settings(backend, node, settings: RootSettings) -> None:
    settings.is_rmv2_root = True
    settings.node_kind = "ROOT"
    backend.set_app_data(node, APP_DATA_SLOT_META, settings.to_json())


def read_lod_settings(backend, node) -> LodSettings | None:
    data = _read_meta_dict(backend, node)
    if data is None or not data.get("is_rmv2_lod"):
        return None
    return LodSettings.from_dict(data)


def write_lod_settings(backend, node, settings: LodSettings) -> None:
    settings.is_rmv2_lod = True
    settings.node_kind = "LOD"
    backend.set_app_data(node, APP_DATA_SLOT_META, settings.to_json())


def read_mesh_settings(backend, node) -> MeshSettings:
    data = _read_meta_dict(backend, node)
    if data is None or data.get("node_kind") != "MESH":
        return MeshSettings()
    return MeshSettings.from_dict(data)


def write_mesh_settings(backend, node, settings: MeshSettings) -> None:
    settings.node_kind = "MESH"
    backend.set_app_data(node, APP_DATA_SLOT_META, settings.to_json())


def read_skeleton_settings(backend, node) -> SkeletonSettings | None:
    data = _read_meta_dict(backend, node)
    if data is None or not data.get("is_rmv2_skeleton"):
        return None
    return SkeletonSettings.from_dict(data)


def write_skeleton_settings(backend, node, settings: SkeletonSettings) -> None:
    settings.is_rmv2_skeleton = True
    settings.node_kind = "SKELETON"
    backend.set_app_data(node, APP_DATA_SLOT_META, settings.to_json())


def read_bone_metadata(backend, node) -> BoneMetadata | None:
    data = _read_meta_dict(backend, node)
    if data is None or data.get("node_kind") != "BONE":
        return None
    return BoneMetadata.from_dict(data)


def write_bone_metadata(backend, node, meta: BoneMetadata) -> None:
    meta.node_kind = "BONE"
    backend.set_app_data(node, APP_DATA_SLOT_META, meta.to_json())
