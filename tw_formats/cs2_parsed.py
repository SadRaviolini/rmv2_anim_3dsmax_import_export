"""Total War: Attila / Rome II companion ``*_tech.cs2.parsed`` and ``tree_metadata.txt`` codec.

Verified directly against Attila's ``empire.retail.dll`` deserializers
(``FUN_10ff5690`` -> ``FUN_11009e60`` -> ``FUN_10ff5290``, ``FUN_11689310``,
``FUN_10ff5930``, ``FUN_10fc3f20``) and all 314 vanilla Attila vegetation
``*_tech.cs2.parsed`` files.

Binary layout (little-endian):
    uint32      version (= 0)
    uint16      name_len (UTF-16LE char count) + UTF-16LE name ("lowest_lod")
    int32       unk_i0 (= -1)
    int32       unk_i1 (= -1)
    uint32      vertex_count
    float32[3]  * vertex_count  (model-space game coordinates, Y-up, metres)
    uint32      face_count
    Face[face_count], each 81 bytes:
        uint32      submesh_index
        uint8       flag (= 0)
        uint32[3]   (v0, v1, v2)
        int32[5]    edge0 = (v0, v1, submesh_index, 0, -1)
        int32[5]    edge1 = (v1, v2, submesh_index, 1, -1)
        int32[5]    edge2 = (v2, v0, submesh_index, 2, -1)
        int32       tail (= 0)
    uint32      emitter_count
    Emitter[emitter_count]:
        uint16      name_len + UTF-16LE name ("action_vfx_fire_smoke_small_loop")
        float32[16] row-major 4x4 transform matrix (translation in row 3: [12..14])
    uint32      group_count (= emitter_count)
    Group[group_count]:
        uint32      face_index_count
        uint16[face_index_count] face indices belonging to this emitter
"""

from __future__ import annotations

import os
import struct
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

DEFAULT_SECTION_NAME = "lowest_lod"
DEFAULT_FIRE_VFX_NAME = "action_vfx_fire_smoke_small_loop"

IDENTITY_4X4: tuple[float, ...] = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)

_FACE_STRUCT = struct.Struct("<IB3I15ii")
assert _FACE_STRUCT.size == 81


class Cs2ParsedError(ValueError):
    """Raised when a ``_tech.cs2.parsed`` file is malformed or truncated."""


@dataclass
class Cs2ParsedFace:
    """Single 81-byte triangle + half-edge record in ``_tech.cs2.parsed``."""

    submesh_index: int = 0
    flag: int = 0
    indices: tuple[int, int, int] = (0, 0, 0)
    edges: tuple[tuple[int, int, int, int, int], ...] = ()
    tail: int = 0

    def resolved_edges(self) -> tuple[tuple[int, int, int, int, int], ...]:
        if len(self.edges) == 3:
            return self.edges
        v0, v1, v2 = self.indices
        sm = int(self.submesh_index)
        return (
            (int(v0), int(v1), sm, 0, -1),
            (int(v1), int(v2), sm, 1, -1),
            (int(v2), int(v0), sm, 2, -1),
        )


@dataclass
class Cs2ParsedVfxEmitter:
    """Fire/smoke VFX emitter entry in ``_tech.cs2.parsed``."""

    name: str = DEFAULT_FIRE_VFX_NAME
    matrix: tuple[float, ...] = IDENTITY_4X4

    @property
    def position(self) -> tuple[float, float, float]:
        """Game-space XYZ translation stored in row 3 (indices 12..14)."""
        if len(self.matrix) >= 15:
            return (
                float(self.matrix[12]),
                float(self.matrix[13]),
                float(self.matrix[14]),
            )
        return (0.0, 0.0, 0.0)

    @classmethod
    def from_position(
        cls,
        pos: Sequence[float],
        name: str = DEFAULT_FIRE_VFX_NAME,
    ) -> Cs2ParsedVfxEmitter:
        px = float(pos[0]) if len(pos) > 0 else 0.0
        py = float(pos[1]) if len(pos) > 1 else 0.0
        pz = float(pos[2]) if len(pos) > 2 else 0.0
        mat = (
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            px, py, pz, 1.0,
        )
        return cls(name=str(name or DEFAULT_FIRE_VFX_NAME), matrix=mat)


@dataclass
class Cs2ParsedTechFile:
    """Decoded Attila / Rome II ``*_tech.cs2.parsed`` file."""

    version: int = 0
    section_name: str = DEFAULT_SECTION_NAME
    unk_i0: int = -1
    unk_i1: int = -1
    vertices: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3), dtype=np.float32)
    )
    faces: list[Cs2ParsedFace] = field(default_factory=list)
    emitters: list[Cs2ParsedVfxEmitter] = field(default_factory=list)
    emitter_face_groups: list[list[int]] = field(default_factory=list)


def _read_wstring(buf: bytes, offset: int) -> tuple[str, int]:
    if offset + 2 > len(buf):
        raise Cs2ParsedError("Unexpected EOF reading UTF-16LE string length")
    (char_count,) = struct.unpack_from("<H", buf, offset)
    offset += 2
    byte_len = char_count * 2
    if offset + byte_len > len(buf):
        raise Cs2ParsedError("Unexpected EOF reading UTF-16LE string payload")
    text = buf[offset : offset + byte_len].decode("utf-16-le")
    return text, offset + byte_len


def _write_wstring(text: str) -> bytes:
    encoded = str(text).encode("utf-16-le")
    char_count = len(encoded) // 2
    if char_count > 0xFFFF:
        raise Cs2ParsedError(f"UTF-16LE string too long: {char_count} chars")
    return struct.pack("<H", char_count) + encoded


def load_cs2_parsed(data: bytes) -> Cs2ParsedTechFile:
    """Parse an Attila / Rome II ``*_tech.cs2.parsed`` binary buffer."""
    buf = bytes(data)
    if len(buf) < 22:
        raise Cs2ParsedError(f"Buffer too small ({len(buf)} bytes) for _tech.cs2.parsed")

    offset = 0
    (version,) = struct.unpack_from("<I", buf, offset)
    offset += 4

    section_name, offset = _read_wstring(buf, offset)
    if offset + 12 > len(buf):
        raise Cs2ParsedError("Unexpected EOF reading _tech.cs2.parsed section header")
    unk_i0, unk_i1, vert_count = struct.unpack_from("<iiI", buf, offset)
    offset += 12

    vert_bytes = vert_count * 12
    if offset + vert_bytes + 4 > len(buf):
        raise Cs2ParsedError(
            f"Unexpected EOF reading {vert_count} vertices in _tech.cs2.parsed"
        )
    vertices = (
        np.frombuffer(buf, dtype="<f4", count=vert_count * 3, offset=offset)
        .reshape(vert_count, 3)
        .copy()
    )
    offset += vert_bytes

    (face_count,) = struct.unpack_from("<I", buf, offset)
    offset += 4
    face_bytes = face_count * _FACE_STRUCT.size
    if offset + face_bytes + 4 > len(buf):
        raise Cs2ParsedError(
            f"Unexpected EOF reading {face_count} faces in _tech.cs2.parsed"
        )

    faces: list[Cs2ParsedFace] = []
    for _ in range(face_count):
        vals = _FACE_STRUCT.unpack_from(buf, offset)
        offset += _FACE_STRUCT.size
        edges = (
            tuple(vals[5:10]),
            tuple(vals[10:15]),
            tuple(vals[15:20]),
        )
        faces.append(
            Cs2ParsedFace(
                submesh_index=int(vals[0]),
                flag=int(vals[1]),
                indices=(int(vals[2]), int(vals[3]), int(vals[4])),
                edges=edges,
                tail=int(vals[20]),
            )
        )

    (emitter_count,) = struct.unpack_from("<I", buf, offset)
    offset += 4
    emitters: list[Cs2ParsedVfxEmitter] = []
    for _ in range(emitter_count):
        ename, offset = _read_wstring(buf, offset)
        if offset + 64 > len(buf):
            raise Cs2ParsedError("Unexpected EOF reading VFX emitter matrix")
        mat = struct.unpack_from("<16f", buf, offset)
        offset += 64
        emitters.append(Cs2ParsedVfxEmitter(name=ename, matrix=tuple(float(v) for v in mat)))

    if offset + 4 > len(buf):
        raise Cs2ParsedError("Unexpected EOF reading emitter face group count")
    (group_count,) = struct.unpack_from("<I", buf, offset)
    offset += 4
    groups: list[list[int]] = []
    for _ in range(group_count):
        if offset + 4 > len(buf):
            raise Cs2ParsedError("Unexpected EOF reading emitter face group length")
        (gcnt,) = struct.unpack_from("<I", buf, offset)
        offset += 4
        if offset + gcnt * 2 > len(buf):
            raise Cs2ParsedError("Unexpected EOF reading emitter face group indices")
        gvals = struct.unpack_from(f"<{gcnt}H", buf, offset)
        offset += gcnt * 2
        groups.append([int(i) for i in gvals])

    if offset != len(buf):
        raise Cs2ParsedError(
            f"Trailing {len(buf) - offset} unparsed bytes in _tech.cs2.parsed"
        )

    return Cs2ParsedTechFile(
        version=int(version),
        section_name=section_name,
        unk_i0=int(unk_i0),
        unk_i1=int(unk_i1),
        vertices=vertices,
        faces=faces,
        emitters=emitters,
        emitter_face_groups=groups,
    )


def save_cs2_parsed(tech: Cs2ParsedTechFile) -> bytes:
    """Serialize a ``Cs2ParsedTechFile`` to Attila / Rome II binary format."""
    verts = np.asarray(tech.vertices, dtype="<f4")
    if verts.size == 0:
        verts = np.zeros((0, 3), dtype="<f4")
    elif verts.ndim != 2 or verts.shape[1] != 3:
        raise Cs2ParsedError(f"Expected vertices shape (N, 3), got {verts.shape}")

    parts: list[bytes] = [
        struct.pack("<I", int(tech.version)),
        _write_wstring(tech.section_name or DEFAULT_SECTION_NAME),
        struct.pack("<iiI", int(tech.unk_i0), int(tech.unk_i1), len(verts)),
        verts.tobytes(),
        struct.pack("<I", len(tech.faces)),
    ]

    for face in tech.faces:
        v0, v1, v2 = face.indices
        e0, e1, e2 = face.resolved_edges()
        parts.append(
            _FACE_STRUCT.pack(
                int(face.submesh_index),
                int(face.flag) & 0xFF,
                int(v0),
                int(v1),
                int(v2),
                *e0,
                *e1,
                *e2,
                int(face.tail),
            )
        )

    parts.append(struct.pack("<I", len(tech.emitters)))
    for em in tech.emitters:
        mat = tuple(float(v) for v in em.matrix)
        if len(mat) != 16:
            mat = IDENTITY_4X4
        parts.append(_write_wstring(em.name or DEFAULT_FIRE_VFX_NAME))
        parts.append(struct.pack("<16f", *mat))

    groups = list(tech.emitter_face_groups)
    while len(groups) < len(tech.emitters):
        groups.append([])
    if len(groups) > len(tech.emitters) and len(tech.emitters) > 0:
        groups = groups[: len(tech.emitters)]

    parts.append(struct.pack("<I", len(groups)))
    for grp in groups:
        parts.append(struct.pack("<I", len(grp)))
        if grp:
            if max(grp) > 0xFFFF:
                raise Cs2ParsedError(
                    f"Face index {max(grp)} exceeds uint16 range in _tech.cs2.parsed"
                )
            parts.append(struct.pack(f"<{len(grp)}H", *(int(i) for i in grp)))

    return b"".join(parts)


def default_fire_vfx_emitters(vertices: np.ndarray) -> list[Cs2ParsedVfxEmitter]:
    """Generate two balanced ``action_vfx_fire_smoke_small_loop`` emitters from model bounds."""
    pts = np.asarray(vertices, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        return [Cs2ParsedVfxEmitter.from_position((0.0, 1.0, 0.0))]

    bmin = pts.min(axis=0)
    bmax = pts.max(axis=0)
    center_xz = 0.5 * (bmin[[0, 2]] + bmax[[0, 2]])
    height = float(bmax[1] - bmin[1])
    if height < 0.25:
        return [
            Cs2ParsedVfxEmitter.from_position(
                (float(center_xz[0]), float(bmax[1]), float(center_xz[1]))
            )
        ]

    # Top-most vertex for crown peak, and mid-lower trunk/foliage centroid
    top_idx = int(np.argmax(pts[:, 1]))
    top_pos = pts[top_idx]
    low_pos = np.array(
        [
            float(center_xz[0]),
            float(bmin[1] + height * 0.35),
            float(center_xz[1]),
        ],
        dtype=np.float64,
    )
    return [
        Cs2ParsedVfxEmitter.from_position(top_pos),
        Cs2ParsedVfxEmitter.from_position(low_pos),
    ]


def build_cs2_parsed_from_meshes(
    submeshes: Sequence[tuple[np.ndarray, np.ndarray]],
    emitters: Sequence[Cs2ParsedVfxEmitter] | None = None,
) -> Cs2ParsedTechFile:
    """Build a valid ``Cs2ParsedTechFile`` from ``(positions_game, indices)`` submeshes.

    Each submesh's triangles are assigned its 0-based ``submesh_index``, and
    every triangle ``0..M-1`` is partitioned into the face group of its nearest
    fire/smoke VFX emitter by triangle centroid.
    """
    vert_chunks: list[np.ndarray] = []
    faces: list[Cs2ParsedFace] = []
    centroids: list[np.ndarray] = []
    base_vert = 0

    for sub_idx, (positions, indices) in enumerate(submeshes):
        pos = np.asarray(positions, dtype=np.float32)
        if pos.ndim != 2 or pos.shape[1] != 3 or len(pos) == 0:
            continue
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        usable = (len(idx) // 3) * 3
        if usable == 0:
            continue
        tris = idx[:usable].reshape(-1, 3)
        vert_chunks.append(pos)
        for t in tris:
            v0 = int(t[0]) + base_vert
            v1 = int(t[1]) + base_vert
            v2 = int(t[2]) + base_vert
            faces.append(
                Cs2ParsedFace(
                    submesh_index=sub_idx,
                    flag=0,
                    indices=(v0, v1, v2),
                    edges=(
                        (v0, v1, sub_idx, 0, -1),
                        (v1, v2, sub_idx, 1, -1),
                        (v2, v0, sub_idx, 2, -1),
                    ),
                    tail=0,
                )
            )
            c = (pos[int(t[0])] + pos[int(t[1])] + pos[int(t[2])]) / 3.0
            centroids.append(c)
        base_vert += len(pos)

    all_verts = (
        np.vstack(vert_chunks).astype(np.float32)
        if vert_chunks
        else np.zeros((0, 3), dtype=np.float32)
    )

    em_list = list(emitters) if emitters else default_fire_vfx_emitters(all_verts)
    if not em_list:
        em_list = [Cs2ParsedVfxEmitter.from_position((0.0, 0.0, 0.0))]

    groups: list[list[int]] = [[] for _ in em_list]
    if faces:
        em_pos = np.array([e.position for e in em_list], dtype=np.float64)
        cent_arr = np.asarray(centroids, dtype=np.float64)
        # Vectorized nearest-emitter assignment
        diff = cent_arr[:, None, :] - em_pos[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        owners = np.argmin(dist2, axis=1)
        for fi, owner in enumerate(owners):
            groups[int(owner)].append(fi)

    return Cs2ParsedTechFile(
        version=0,
        section_name=DEFAULT_SECTION_NAME,
        unk_i0=-1,
        unk_i1=-1,
        vertices=all_verts,
        faces=faces,
        emitters=em_list,
        emitter_face_groups=groups,
    )


def companion_cs2_parsed_path(rmv2_filepath: str) -> str:
    """Return ``<stem>_tech.cs2.parsed`` alongside ``<stem>.rigid_model_v2``."""
    base, _ext = os.path.splitext(rmv2_filepath)
    return f"{base}_tech.cs2.parsed"


@dataclass
class TreeMetadataEntry:
    """Single row parsed from ``BattleTerrain/vegetation/trees/tree_metadata.txt``."""

    filename: str
    coll_x: float = 0.0
    coll_y: float = 0.0
    coll_z: float = 0.0
    coll_height: float = 0.0
    coll_radius: float = 0.0
    lod1: float = 80.0
    lod2: float = 160.0
    lod3: float = 300.0
    lod4: float = 3000.0
    burnable: bool = True


def _normalize_rel_path(path: str) -> str:
    return path.replace("\\", "/").strip().lstrip("/").lower()


def find_tree_metadata_entry(rmv2_filepath: str) -> TreeMetadataEntry | None:
    """Look up an RMV2 file in a nearby ``tree_metadata.txt`` (read-only).

    Walks up to 3 parent directories looking for ``tree_metadata.txt`` (which
    ships at ``BattleTerrain/vegetation/trees/tree_metadata.txt`` in Attila).
    Matches either by full relative suffix or ``<species_dir>/<filename>``.
    """
    if not rmv2_filepath:
        return None
    abs_path = os.path.abspath(rmv2_filepath)
    cur = os.path.dirname(abs_path)
    meta_path: str | None = None
    for _ in range(4):
        cand = os.path.join(cur, "tree_metadata.txt")
        if os.path.isfile(cand):
            meta_path = cand
            break
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    if meta_path is None:
        return None

    rel_from_meta = _normalize_rel_path(os.path.relpath(abs_path, os.path.dirname(meta_path)))
    base_name = os.path.basename(abs_path).lower()

    try:
        with open(meta_path, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return None

    if not lines:
        return None
    header = [col.strip() for col in lines[0].split("\t")]
    idx = {name: i for i, name in enumerate(header)}
    if "Filename" not in idx:
        return None

    def _f(parts: list[str], key: str, default: float = 0.0) -> float:
        col = idx.get(key)
        if col is None or col >= len(parts):
            return default
        try:
            return float(parts[col])
        except ValueError:
            return default

    fallback_match: TreeMetadataEntry | None = None
    for raw in lines[1:]:
        if not raw.strip():
            continue
        parts = raw.split("\t")
        fname = parts[idx["Filename"]].strip()
        norm = _normalize_rel_path(fname)
        entry = TreeMetadataEntry(
            filename=fname,
            coll_x=_f(parts, "CollX", 0.0),
            coll_y=_f(parts, "CollY", 0.0),
            coll_z=_f(parts, "CollZ", 0.0),
            coll_height=_f(parts, "CollHeight", 0.0),
            coll_radius=_f(parts, "CollRadius", 0.0),
            lod1=_f(parts, "Lod1", 80.0),
            lod2=_f(parts, "Lod2", 160.0),
            lod3=_f(parts, "Lod3", 300.0),
            lod4=_f(parts, "Lod4", 3000.0),
            burnable=bool(round(_f(parts, "Burnable", 1.0))),
        )
        if norm.endswith("/" + rel_from_meta) or norm == rel_from_meta:
            return entry
        if fallback_match is None and os.path.basename(norm) == base_name:
            fallback_match = entry
    return fallback_match


def format_tree_metadata_row(
    pack_path: str,
    *,
    coll_center: Sequence[float] = (0.0, 0.0, 0.0),
    coll_height: float = 0.0,
    coll_radius: float = 0.0,
    lod_distances: Iterable[float] = (80.0, 160.0, 300.0, 3000.0),
    burnable: bool = True,
) -> str:
    """Format a tab-separated Attila ``tree_metadata.txt`` entry line."""
    dists = [float(d) for d in lod_distances]
    defaults = (80.0, 160.0, 300.0, 3000.0)
    while len(dists) < 4:
        dists.append(defaults[len(dists)])
    cx = float(coll_center[0]) if len(coll_center) > 0 else 0.0
    cy = float(coll_center[1]) if len(coll_center) > 1 else 0.0
    cz = float(coll_center[2]) if len(coll_center) > 2 else 0.0

    def _fmt(v: float) -> str:
        r = round(float(v), 4)
        if abs(r - round(r)) < 1e-4:
            return str(round(r))
        return f"{r:g}"

    return "\t".join(
        [
            str(pack_path).replace("\\", "/"),
            _fmt(cx),
            _fmt(cy),
            _fmt(cz),
            _fmt(coll_height),
            _fmt(coll_radius),
            _fmt(dists[0]),
            _fmt(dists[1]),
            _fmt(dists[2]),
            _fmt(dists[3]),
            "1" if burnable else "0",
        ]
    )
