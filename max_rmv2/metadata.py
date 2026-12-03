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

RMV2_VERSIONS = (5, 6, 7, 8)
ANIM_VERSIONS = (4, 5, 6, 7, 8)

VERTEX_FORMAT_ITEMS = [
    ("AUTO", "Auto", "Static if the mesh has no bone weights, otherwise Cinematic (4 influences)"),
    ("STATIC", "Static", "No bone weights (buildings, props). 2 UV channels"),
    ("WEIGHTED", "Weighted", "2 bone influences per vertex"),
    ("CINEMATIC", "Cinematic", "4 bone influences per vertex"),
    ("POSITION16", "Position (float)", "Four float32 - position only, used by decals (16 bytes)"),
    ("POSITION_HALF", "Position (half)", "A half4 position and nothing else, under a terrain tile (8 bytes)"),
    ("POSITION_UV", "Position+UV", "Position and one UV, no tangent frame (12 bytes)"),
    ("GRASS", "Grass", "Position, float32 UVs and a byte tangent frame (28 bytes)"),
    ("TREE_BILLBOARD", "Tree Billboard", "Position, normal and UV as halves, plus four unused (28 bytes)"),
    ("VEGETATION", "Vegetation", "Trees and shrubs: half tangent frame, rest position and 8 wind weights (60 bytes)"),
    ("SWAY", "Sway", "Wind-swayed props: half pos/normal/UV + colour alpha sway weight (20 bytes)"),
    ("COLLISION", "Collision", "Float32 position and normal, no UVs (24 bytes)"),
    ("S2_POSITION_UV", "Shogun 2 Position+UV", "Position and one UV only, no tangent frame (12 bytes)"),
    ("S2_STATIC", "Shogun 2 Static", "Like Static with a single UV channel (28 bytes)"),
    ("S2_STATIC_FLOAT", "Shogun 2 Static (float)", "Static with full float32 positions and UVs (44 bytes)"),
    ("S2_BOW_WAVE", "Shogun 2 Bow Wave", "Ship bow wave layout (24 bytes)"),
]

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
class RootSettings(_JsonMixin):
    is_rmv2_root: bool = True
    version: int = 8
    skeleton_name: str = ""
    attach_points: list[AttachPointData] = field(default_factory=list)
    lod_overrides: list[LodOverrideData] = field(default_factory=list)
    node_kind: str = "ROOT"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RootSettings:
        return cls(
            is_rmv2_root=bool(data.get("is_rmv2_root", True)),
            version=int(data.get("version", 8)),
            skeleton_name=str(data.get("skeleton_name", "")),
            attach_points=[
                AttachPointData.from_dict(ap)
                for ap in data.get("attach_points", [])
            ],
            lod_overrides=[
                LodOverrideData.from_dict(ov)
                for ov in data.get("lod_overrides", [])
            ],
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


def default_lod_overrides(version: int, rigged: bool) -> list[LodOverrideData]:
    """Build 4 default auto-LOD override rows matching Blender's export_rmv2."""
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


def ensure_default_textures(settings: MeshSettings) -> None:
    """Populate missing core texture slots once for scratch/uninitialized meshes."""
    if settings.textures_initialized:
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
