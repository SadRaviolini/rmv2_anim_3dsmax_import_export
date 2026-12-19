"""Binary reader/writer for Creative Assembly's .windows_model format
(Empire, Napoleon, and legacy building support in Shogun 2).

Pure Python + NumPy (no 3ds Max / Blender dependency) so it can be tested
independently and shared cleanly across tools.

Container layout (verified byte-for-byte against 201 vanilla Napoleon files):

    u32         part count
    part count times:
        u32     char_count
        wchar   name[char_count]          UTF-16LE, e.g. "windowa01_mat_0", "doora01_mat_0"
    part count times:
        u32     magic                     0x12345678 (arm_format.ARM_MAGIC)
        u32     version                   ARM object version (4 or 5 in vanilla; 1..5 supported)
        <body>                            exact arm_format.read_object_body() layout
                                          (textures, params, 20-float vertices, u32 indices;
                                          never carries a trailing bone_index)
    6 * f32     bounding_box              overall AABB (min_x, min_y, min_z, max_x, max_y, max_z)

Coordinates are in Total War game space (right-handed, Y-up, metres).
Per-vertex colours use the same on-disk ARGB [A, R, G, B] float4 ordering as
`.rigid_model` and `.animatable_rigid_model` (see `arm_format.argb_to_rgba`
and `arm_format.rgba_to_argb`). All binary data is little-endian.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

try:
    from . import arm_format as armf
except ImportError:  # imported flat, as some unit tests do
    import arm_format as armf

MAGIC = armf.ARM_MAGIC
SUPPORTED_VERSIONS = armf.SUPPORTED_VERSIONS
_BBOX_SIZE = armf._BBOX_SIZE


class WindowsModelError(Exception):
    """Raised when a .windows_model file cannot be parsed or serialized."""


@dataclass
class WindowsModelPart:
    """One named window or door mesh entry inside a `.windows_model` container."""

    name: str = ""
    mesh: armf.ArmMesh = field(default_factory=lambda: armf.ArmMesh(version=5))


@dataclass
class WindowsModelFile:
    """Decoded `.windows_model` file."""

    parts: list[WindowsModelPart] = field(default_factory=list)
    bounding_box: tuple[float, float, float, float, float, float] | None = None

    @property
    def version(self) -> int:
        return int(self.parts[0].mesh.version) if self.parts else 5

    def computed_bounding_box(
        self,
    ) -> tuple[float, float, float, float, float, float]:
        """Axis-aligned bounding box covering every non-empty part's vertices."""
        clouds = [p.mesh.positions for p in self.parts if p.mesh.vertex_count]
        if not clouds:
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        stacked = np.concatenate(clouds, axis=0)
        lo = stacked.min(axis=0)
        hi = stacked.max(axis=0)
        return (
            float(lo[0]),
            float(lo[1]),
            float(lo[2]),
            float(hi[0]),
            float(hi[1]),
            float(hi[2]),
        )


def _read_u32_utf16(r: armf._Reader, index: int) -> str:
    char_count = r.u32()
    if char_count > 65536:
        raise WindowsModelError(
            f"Part name {index}: implausible character count {char_count}"
        )
    byte_len = char_count * 2
    r._need(byte_len)
    raw = r.data[r.off : r.off + byte_len]
    r.off += byte_len
    return raw.decode("utf-16-le", errors="replace")


def _write_u32_utf16(out: bytearray, text: str) -> None:
    raw = text.encode("utf-16-le", errors="replace")
    out += struct.pack("<I", len(raw) // 2)
    out += raw


def load(data: bytes) -> WindowsModelFile:
    """Parse a `.windows_model` binary buffer."""
    r = armf._Reader(data)
    try:
        count = r.u32()
    except armf.ArmFormatError as exc:
        raise WindowsModelError(str(exc)) from exc

    if count > 100000:
        raise WindowsModelError(f"Implausible part count {count}")

    names: list[str] = []
    for i in range(count):
        try:
            names.append(_read_u32_utf16(r, i))
        except armf.ArmFormatError as exc:
            raise WindowsModelError(f"Part name {i}: {exc}") from exc

    parts: list[WindowsModelPart] = []
    for i in range(count):
        try:
            magic = r.u32()
            if magic != MAGIC:
                raise WindowsModelError(
                    f"Part {i} ('{names[i]}'): bad magic 0x{magic:08x} "
                    f"(expected 0x{MAGIC:08x}) - is this really a .windows_model file?"
                )
            version = r.u32()
            if version not in SUPPORTED_VERSIONS:
                raise WindowsModelError(
                    f"Part {i} ('{names[i]}'): unsupported version {version} "
                    f"(supported: {SUPPORTED_VERSIONS})"
                )
            mesh = armf.ArmMesh(version=version, bone_index=None)
            armf.read_object_body(r, mesh, i)
            mesh.bone_index = None
            parts.append(WindowsModelPart(name=names[i], mesh=mesh))
        except armf.ArmFormatError as exc:
            raise WindowsModelError(f"Part {i} ('{names[i]}'): {exc}") from exc

    bbox: tuple[float, float, float, float, float, float] | None = None
    if r.remaining == _BBOX_SIZE:
        vals = r.unpack("<6f")
        bbox = (
            float(vals[0]),
            float(vals[1]),
            float(vals[2]),
            float(vals[3]),
            float(vals[4]),
            float(vals[5]),
        )
    elif r.remaining != 0:
        raise WindowsModelError(
            f"{r.remaining} unparsed bytes at the end of .windows_model "
            f"(expected 0 or {_BBOX_SIZE}-byte bounding box)"
        )

    return WindowsModelFile(parts=parts, bounding_box=bbox)


def save(wm: WindowsModelFile) -> bytes:
    """Serialize a `WindowsModelFile` to bytes."""
    out = bytearray()
    out += struct.pack("<I", len(wm.parts))

    for part in wm.parts:
        _write_u32_utf16(out, str(part.name))

    for i, part in enumerate(wm.parts):
        mesh = part.mesh
        if mesh.version not in SUPPORTED_VERSIONS:
            raise WindowsModelError(
                f"Part {i} ('{part.name}'): cannot write version {mesh.version} "
                f"(writable: {SUPPORTED_VERSIONS})"
            )
        out += struct.pack("<II", MAGIC, int(mesh.version))
        try:
            armf.write_object_body(out, mesh, i)
        except armf.ArmFormatError as exc:
            raise WindowsModelError(f"Part {i} ('{part.name}'): {exc}") from exc

    bbox = wm.bounding_box if wm.bounding_box is not None else wm.computed_bounding_box()
    if len(bbox) != 6:
        raise WindowsModelError(
            f"Bounding box must have 6 floats (min xyz, max xyz), got {len(bbox)}"
        )
    out += struct.pack("<6f", *(float(v) for v in bbox))
    return bytes(out)
