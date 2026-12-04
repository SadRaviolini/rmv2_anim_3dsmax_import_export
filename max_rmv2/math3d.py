"""Pure-NumPy coordinate, quaternion, Matrix3, and tangent-space math for 3ds Max.

Zero `pymxs` dependency so every geometric invariant stays unit-testable on Linux.

Coordinate conventions
----------------------
* Total War game space: Y-up, effectively left-handed.
* 3ds Max world space:  Z-up, right-handed (same basis as Blender).

The game <-> 3ds Max map carries one reflection (determinant -1):

    max  (x, y, z) = (-game.x, -game.z, game.y)
    game (x, y, z) = (-max.x,   max.z,  -max.y)

Quaternion conjugation under a reflection conjugates the pseudo-vector axis
through the negated linear map, leaving w unchanged:

    game (qx, qy, qz, qw) -> max wxyz = (qw, qx, qz, -qy)
    max  (qw, qx, qy, qz) -> game xyzw = (qx, -qz, qy, qw)

Matrix convention
-----------------
Internally all 4x4 matrices use standard column-vector convention
(v_world = M_col @ v_local, M_world = M_parent @ M_local).
3ds Max `Matrix3` uses row-vector convention (v_world = v_local * M_max), so
`M_max = M_col.T`: row1..row3 are the first three columns of `M_col`, and
row4 is the translation column `M_col[:3, 3]`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from tw_formats import utils

GAME_TO_MAX_M3 = utils.GAME_TO_ZUP_M3.astype(np.float64)

SYSTEM_UNIT_TO_METERS: dict[str, float] = {
    "inches": 0.0254,
    "feet": 0.3048,
    "miles": 1609.344,
    "millimeters": 0.001,
    "centimeters": 0.01,
    "meters": 1.0,
    "kilometers": 1000.0,
}

_UNIT_ALIASES: dict[str, str] = {
    "inch": "inches",
    "in": "inches",
    "foot": "feet",
    "ft": "feet",
    "mile": "miles",
    "mi": "miles",
    "millimeter": "millimeters",
    "millimetres": "millimeters",
    "millimetre": "millimeters",
    "mm": "millimeters",
    "centimeter": "centimeters",
    "centimetres": "centimeters",
    "centimetre": "centimeters",
    "cm": "centimeters",
    "meter": "meters",
    "metres": "meters",
    "metre": "meters",
    "m": "meters",
    "kilometer": "kilometers",
    "kilometres": "kilometers",
    "kilometre": "kilometers",
    "km": "kilometers",
}


def _normalize_unit_type(unit_type: str) -> str:
    norm = str(unit_type).strip().lstrip("#").lower()
    return _UNIT_ALIASES.get(norm, norm)


def unit_to_meters_factor(unit_type: str = "meters", unit_scale: float = 1.0) -> float:
    """Return game metres per 1 3ds Max system unit."""
    norm = _normalize_unit_type(unit_type)
    if norm not in SYSTEM_UNIT_TO_METERS:
        raise ValueError(f"Unsupported 3ds Max system unit type: {unit_type!r}")
    scale = float(unit_scale)
    if scale <= 0.0:
        raise ValueError(f"3ds Max system unit scale must be positive, got {unit_scale!r}")
    return SYSTEM_UNIT_TO_METERS[norm] * scale


def meters_to_unit_factor(unit_type: str = "meters", unit_scale: float = 1.0) -> float:
    """Return 3ds Max system units per 1 game metre."""
    return 1.0 / unit_to_meters_factor(unit_type, unit_scale)


def resolve_import_scale(
    backend: Any,
    global_scale: float = 1.0,
    auto_unit_scale: bool = True,
) -> float:
    """Resolve effective game-metres -> scene-units multiplier for import."""
    factor = 1.0
    if auto_unit_scale and backend is not None and hasattr(backend, "get_meters_to_scene_units"):
        factor = float(backend.get_meters_to_scene_units())
    return float(global_scale) * factor


def resolve_export_scale(
    backend: Any,
    global_scale: float = 1.0,
    auto_unit_scale: bool = True,
) -> float:
    """Resolve effective scene-units -> game-metres multiplier for export."""
    factor = 1.0
    if auto_unit_scale and backend is not None and hasattr(backend, "get_scene_units_to_meters"):
        factor = float(backend.get_scene_units_to_meters())
    return float(global_scale) * factor


def format_system_unit_summary(unit_type: str, unit_scale: float = 1.0) -> str:
    """Human-readable summary of active 3ds Max system units and metric conversion."""
    norm = _normalize_unit_type(unit_type)
    factor = meters_to_unit_factor(norm, unit_scale)
    return f"1 Unit = {float(unit_scale):g} {norm.capitalize()} (1 m = {factor:.6g} units)"


def game_to_max_points(arr: np.ndarray) -> np.ndarray:
    """(n, 3) game-space -> (n, 3) 3ds Max Z-up space."""
    return utils.game_to_zup(arr)


def max_to_game_points(arr: np.ndarray) -> np.ndarray:
    """(n, 3) 3ds Max Z-up space -> (n, 3) game-space."""
    return utils.zup_to_game(arr)


def game_to_max_v(v) -> tuple[float, float, float]:
    """Single vector: game-space -> 3ds Max Z-up space."""
    return utils.game_to_zup_v(v)


def max_to_game_v(v) -> tuple[float, float, float]:
    """Single vector: 3ds Max Z-up space -> game-space."""
    return utils.zup_to_game_v(v)


def game_quat_xyzw_to_max_wxyz(q_xyzw) -> np.ndarray:
    """Game quaternion (x, y, z, w) -> normalized Max-space (w, x, y, z)."""
    q = np.array(
        [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[2]), -float(q_xyzw[1])],
        dtype=np.float64,
    )
    norm = float(np.linalg.norm(q))
    if norm <= 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / norm


def max_quat_wxyz_to_game_xyzw(q_wxyz) -> tuple[float, float, float, float]:
    """Max-space quaternion (w, x, y, z) -> game-space (x, y, z, w)."""
    w = float(q_wxyz[0])
    x = float(q_wxyz[1])
    y = float(q_wxyz[2])
    z = float(q_wxyz[3])
    return (x, -z, y, w)


def quat_wxyz_to_mat3(q_wxyz) -> np.ndarray:
    """Unit quaternion (w, x, y, z) -> 3x3 float64 rotation matrix (column-vector)."""
    q = np.asarray(q_wxyz, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / norm
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def mat3_to_quat_wxyz(mat3: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix (column-vector) -> unit quaternion (w, x, y, z)."""
    m = np.asarray(mat3, dtype=np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / norm


def compose_mat4(rot_wxyz, translation, scale=1.0) -> np.ndarray:
    """Build 4x4 float64 column-vector transform from (wxyz quat, xyz, scalar/vec3 scale)."""
    m4 = np.eye(4, dtype=np.float64)
    rot3 = quat_wxyz_to_mat3(rot_wxyz)
    if np.ndim(scale) == 0:
        svec = np.array([float(scale)] * 3, dtype=np.float64)
    else:
        svec = np.asarray(scale, dtype=np.float64)
    m4[:3, :3] = rot3 * svec[None, :]
    m4[:3, 3] = np.asarray(translation, dtype=np.float64)
    return m4


def decompose_mat4(m4: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompose 4x4 column-vector matrix -> (translation (3,), quat_wxyz (4,), scale (3,))."""
    m = np.asarray(m4, dtype=np.float64)
    trans = m[:3, 3].copy()
    cols = m[:3, :3].copy()
    sx = float(np.linalg.norm(cols[:, 0]))
    sy = float(np.linalg.norm(cols[:, 1]))
    sz = float(np.linalg.norm(cols[:, 2]))
    if float(np.linalg.det(cols)) < 0.0:
        sx = -sx
    rot3 = np.eye(3, dtype=np.float64)
    if abs(sx) > 1e-12:
        rot3[:, 0] = cols[:, 0] / sx
    if abs(sy) > 1e-12:
        rot3[:, 1] = cols[:, 1] / sy
    if abs(sz) > 1e-12:
        rot3[:, 2] = cols[:, 2] / sz
    # Re-orthogonalize rotation slightly in case of numerical skew
    u, _, vt = np.linalg.svd(rot3)
    rot3 = u @ vt
    if np.linalg.det(rot3) < 0.0:
        u[:, -1] *= -1.0
        rot3 = u @ vt
    quat = mat3_to_quat_wxyz(rot3)
    return trans, quat, np.array([sx, sy, sz], dtype=np.float64)


def mat4_to_max_rows(
    m4: np.ndarray,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Convert 4x4 column-vector matrix to 3ds Max Matrix3 row1..row4 tuples."""
    m = np.asarray(m4, dtype=np.float64)
    return (
        (float(m[0, 0]), float(m[1, 0]), float(m[2, 0])),
        (float(m[0, 1]), float(m[1, 1]), float(m[2, 1])),
        (float(m[0, 2]), float(m[1, 2]), float(m[2, 2])),
        (float(m[0, 3]), float(m[1, 3]), float(m[2, 3])),
    )


def max_rows_to_mat4(row1, row2, row3, row4) -> np.ndarray:
    """Convert 3ds Max Matrix3 row1..row4 into 4x4 float64 column-vector matrix."""
    m = np.eye(4, dtype=np.float64)
    m[:3, 0] = np.asarray(row1, dtype=np.float64)
    m[:3, 1] = np.asarray(row2, dtype=np.float64)
    m[:3, 2] = np.asarray(row3, dtype=np.float64)
    m[:3, 3] = np.asarray(row4, dtype=np.float64)
    return m


def attach_matrix_game_to_max_mat4(matrix12, scale: float = 1.0) -> np.ndarray:
    """3x4 row-major game matrix -> 4x4 Max-space column-vector matrix."""
    m = np.eye(4, dtype=np.float64)
    m[0, :4] = matrix12[0:4]
    m[1, :4] = matrix12[4:8]
    m[2, :4] = matrix12[8:12]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = GAME_TO_MAX_M3 @ m[:3, :3] @ GAME_TO_MAX_M3.T
    out[:3, 3] = (GAME_TO_MAX_M3 @ m[:3, 3]) * float(scale)
    return out


def keep_quaternion_hemisphere(rotations: np.ndarray) -> np.ndarray:
    """Negate quaternions in place so each bone track stays continuous across frames."""
    for f in range(1, len(rotations)):
        flip = np.sum(rotations[f] * rotations[f - 1], axis=1) < 0.0
        rotations[f, flip] *= -1.0
    return rotations


def compute_tangents_and_binormals(
    positions: np.ndarray,
    uvs: np.ndarray,
    normals: np.ndarray,
    tris: np.ndarray,
    loop_vidx: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-loop tangents and binormals in Z-up space.

    Matches Total War's convention: `binormal` points along `+v` of the file's
    UVs (`-dP/dv_dcc` since DCC UVs have flipped V relative to DirectX UVs).

    Supports either:
    - `loop_vidx` provided: `tris` are triangle loop indices `(T, 3)` into
      per-loop `uvs (nl, 2)` and `normals (nl, 3)`, and `positions` is `(nv, 3)`.
    - `loop_vidx` is None: `tris` are vertex indices `(T, 3)` into `positions (nv, 3)`,
      and `uvs`/`normals` are either per-loop `(3*T, ...)` or per-vertex `(nv, ...)`.
    """
    pos = np.asarray(positions, dtype=np.float64)
    uv = np.asarray(uvs, dtype=np.float64)
    nrm = np.asarray(normals, dtype=np.float64)
    tris_arr = np.asarray(tris, dtype=np.int64).reshape(-1, 3)

    if loop_vidx is None:
        if len(uv) == tris_arr.size and len(nrm) == tris_arr.size:
            tri_loops = np.arange(tris_arr.size, dtype=np.int64).reshape(-1, 3)
            lv = tris_arr.ravel()
        else:
            tri_loops = tris_arr
            lv = np.arange(len(pos), dtype=np.int64)
    else:
        tri_loops = tris_arr
        lv = np.asarray(loop_vidx, dtype=np.int64)

    nl = len(nrm)
    if len(tri_loops) == 0 or nl == 0:
        return np.zeros((nl, 3), dtype=np.float32), np.zeros((nl, 3), dtype=np.float32)

    p = pos[lv[tri_loops]]  # (T, 3, 3)
    t_uv = uv[tri_loops]    # (T, 3, 2)
    e1 = p[:, 1] - p[:, 0]
    e2 = p[:, 2] - p[:, 0]
    d1 = t_uv[:, 1] - t_uv[:, 0]
    d2 = t_uv[:, 2] - t_uv[:, 0]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    usable = np.abs(det) > 1e-12
    safe_det = np.where(usable, det, 1.0)

    dp_du = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / safe_det[:, None]
    dp_dv = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / safe_det[:, None]

    # Fallback tangent per triangle when UVs are degenerate
    tri_n = np.cross(e1, e2)
    ref = np.where(
        np.abs(tri_n[:, 1:2]) < 0.9 * np.maximum(np.linalg.norm(tri_n, axis=1, keepdims=True), 1e-12),
        np.array([[0.0, 1.0, 0.0]]),
        np.array([[1.0, 0.0, 0.0]]),
    )
    fallback_t = np.cross(tri_n, ref)
    dp_du = np.where(usable[:, None], dp_du, fallback_t)

    tangents = np.zeros((nl, 3), dtype=np.float64)
    signs = np.ones(nl, dtype=np.float64)
    for corner in range(3):
        loops = tri_loops[:, corner]
        np.add.at(tangents, loops, dp_du)

    # Orthonormalize tangents against each loop's normal
    nrm_unit = utils.normalize_rows(nrm, fallback=(0.0, 0.0, 1.0)).astype(np.float64)
    dot = (tangents * nrm_unit).sum(axis=1, keepdims=True)
    tangents = tangents - nrm_unit * dot

    # Ensure zero tangents (e.g. collinear triangle + zero UV) get valid perpendicular axis
    t_lens = np.linalg.norm(tangents, axis=1)
    bad_t = t_lens < 1e-12
    if np.any(bad_t):
        n_bad = nrm_unit[bad_t]
        ref_bad = np.where(
            np.abs(n_bad[:, 1:2]) < 0.9,
            np.array([[0.0, 1.0, 0.0]]),
            np.array([[1.0, 0.0, 0.0]]),
        )
        tangents[bad_t] = np.cross(n_bad, ref_bad)

    tangents_unit = utils.normalize_rows(tangents, fallback=(1.0, 0.0, 0.0)).astype(np.float64)

    for corner in range(3):
        loops = tri_loops[:, corner]
        frame = np.cross(nrm_unit[loops], tangents_unit[loops])
        along = -np.einsum("ij,ij->i", frame, dp_dv)
        decided = usable & (np.abs(along) > 1e-12)
        signs[loops[decided]] = np.where(along[decided] > 0.0, 1.0, -1.0)

    binormals = np.cross(nrm_unit, tangents_unit) * signs[:, None]
    binormals_unit = utils.normalize_rows(binormals, fallback=(0.0, 1.0, 0.0))
    return tangents_unit.astype(np.float32), binormals_unit.astype(np.float32)
