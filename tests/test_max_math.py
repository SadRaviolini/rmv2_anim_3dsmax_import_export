"""Unit tests for max_rmv2.math3d coordinate, quaternion, Matrix3, and tangent math."""

from __future__ import annotations

import numpy as np

from max_rmv2 import math3d


def _game_quat_xyzw_to_mat3(q_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = q_xyzw / np.linalg.norm(q_xyzw)
    return math3d.quat_wxyz_to_mat3(np.array([w, x, y, z], dtype=np.float64))


def test_reflection_and_involution() -> None:
    assert abs(np.linalg.det(math3d.GAME_TO_MAX_M3) + 1.0) < 1e-12
    rng = np.random.default_rng(42)
    pts = rng.uniform(-50.0, 50.0, size=(32, 3)).astype(np.float32)

    pts_max = math3d.game_to_max_points(pts)
    assert np.allclose(pts_max, np.column_stack([-pts[:, 0], -pts[:, 2], pts[:, 1]]))
    assert np.allclose(math3d.max_to_game_points(pts_max), pts, atol=1e-6)

    for v in [(1.2, -3.4, 5.6), (-0.1, 0.0, 2.5)]:
        vm = math3d.game_to_max_v(v)
        assert vm == (-v[0], -v[2], v[1])
        assert np.allclose(math3d.max_to_game_v(vm), v, atol=1e-12)


def test_quaternion_conjugation_equivariance() -> None:
    rng = np.random.default_rng(7)
    for _ in range(25):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        angle = rng.uniform(-np.pi, np.pi)
        s = np.sin(0.5 * angle)
        q_game = np.array([*(axis * s), np.cos(0.5 * angle)], dtype=np.float64)

        q_max = math3d.game_quat_xyzw_to_max_wxyz(q_game)
        back_game = np.array(math3d.max_quat_wxyz_to_game_xyzw(q_max), dtype=np.float64)
        # q and -q represent identical orientation
        assert np.allclose(q_game, back_game, atol=1e-12) or np.allclose(
            q_game, -back_game, atol=1e-12
        )

        # Equivariance: M(q_max) * game_to_max(v) == game_to_max(M(q_game) * v)
        vec = rng.normal(size=3)
        rg = _game_quat_xyzw_to_mat3(q_game)
        rm = math3d.quat_wxyz_to_mat3(q_max)
        lhs = rm @ np.array(math3d.game_to_max_v(vec))
        rhs = np.array(math3d.game_to_max_v(rg @ vec))
        assert np.allclose(lhs, rhs, atol=1e-11)

    # Zero-norm fallback
    assert np.allclose(
        math3d.game_quat_xyzw_to_max_wxyz((0.0, 0.0, 0.0, 0.0)), [1.0, 0.0, 0.0, 0.0]
    )


def test_mat3_to_quat_all_shepperd_branches() -> None:
    quats = [
        np.array([1.0, 0.0, 0.0, 0.0]),          # identity (trace > 0)
        np.array([0.0, 1.0, 0.0, 0.0]),          # 180° around X (m00 max)
        np.array([0.0, 0.0, 1.0, 0.0]),          # 180° around Y (m11 max)
        np.array([0.0, 0.0, 0.0, 1.0]),          # 180° around Z (m22 max)
        np.array([0.2, 0.9, -0.3, 0.2]),         # arbitrary m00 branch
        np.array([0.2, -0.3, 0.9, 0.2]),         # arbitrary m11 branch
        np.array([0.2, 0.2, -0.3, 0.9]),         # arbitrary m22 branch
    ]
    for q in quats:
        q = q / np.linalg.norm(q)
        m = math3d.quat_wxyz_to_mat3(q)
        q_out = math3d.mat3_to_quat_wxyz(m)
        m_back = math3d.quat_wxyz_to_mat3(q_out)
        assert np.allclose(m, m_back, atol=1e-11)


def test_compose_decompose_and_max_row_convention() -> None:
    q = np.array([0.85, 0.25, -0.35, 0.3], dtype=np.float64)
    q /= np.linalg.norm(q)
    t = np.array([3.5, -2.25, 7.75], dtype=np.float64)
    scale = np.array([-1.5, 2.0, 0.75], dtype=np.float64)

    m4 = math3d.compose_mat4(q, t, scale)
    t_out, q_out, s_out = math3d.decompose_mat4(m4)
    assert np.allclose(t_out, t, atol=1e-11)
    assert np.allclose(math3d.compose_mat4(q_out, t_out, s_out), m4, atol=1e-11)

    rows = math3d.mat4_to_max_rows(m4)
    m4_back = math3d.max_rows_to_mat4(*rows)
    assert np.allclose(m4_back, m4, atol=1e-12)

    # Verify v_local_row * Matrix3_rows == (M_col @ v_local_col)[:3]
    m3x4_rows = np.vstack([np.array(r, dtype=np.float64) for r in rows])  # (4, 3)
    pt = np.array([1.2, -0.7, 2.4, 1.0], dtype=np.float64)
    row_vec_world = pt @ m3x4_rows
    col_vec_world = (m4 @ pt)[:3]
    assert np.allclose(row_vec_world, col_vec_world, atol=1e-12)


def test_attach_matrix_and_hemisphere() -> None:
    theta = 0.6
    c, s = np.cos(theta), np.sin(theta)
    # Row-major 3x4 game matrix: rotate around game Y and translate
    game_m12 = [c, 0.0, s, 1.5, 0.0, 1.0, 0.0, 2.0, -s, 0.0, c, -3.0]
    m4 = math3d.attach_matrix_game_to_max_mat4(game_m12, scale=2.0)
    assert np.allclose(m4[:3, 3], [-3.0, 6.0, 4.0], atol=1e-12)
    pt_g = np.array([1.0, 2.0, 3.0])
    rg = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    assert np.allclose(
        m4[:3, :3] @ np.array(math3d.game_to_max_v(pt_g)),
        np.array(math3d.game_to_max_v(rg @ pt_g)),
        atol=1e-12,
    )

    rots = np.array(
        [
            [[0.0, 0.0, 0.0, 1.0]],
            [[0.0, 0.0, -0.1, -0.99498744]],
            [[0.0, 0.0, 0.2, 0.9797959]],
        ],
        dtype=np.float32,
    )
    math3d.keep_quaternion_hemisphere(rots)
    assert float(np.dot(rots[0, 0], rots[1, 0])) > 0.0
    assert float(np.dot(rots[1, 0], rots[2, 0])) > 0.0


def test_compute_tangents_and_binormals() -> None:
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32
    )
    normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (3, 1))
    # Max V goes bottom->top, whereas file v = 1 - V points along -Y
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    tris = np.array([[0, 1, 2]], dtype=np.int32)

    tangents, binormals = math3d.compute_tangents_and_binormals(
        positions, uvs, normals, tris
    )
    assert tangents.shape == (3, 3)
    assert binormals.shape == (3, 3)
    assert np.allclose(np.linalg.norm(tangents, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(binormals, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.sum(tangents * normals, axis=1), 0.0, atol=1e-5)
    assert np.allclose(np.sum(binormals * normals, axis=1), 0.0, atol=1e-5)
    # +u aligns with +X, file +v (-dP/dV_dcc) aligns with -Y
    assert np.allclose(tangents[0], [1.0, 0.0, 0.0], atol=1e-5)
    assert np.allclose(binormals[0], [0.0, -1.0, 0.0], atol=1e-5)

    # Degenerate UV fallback still produces valid orthonormal basis
    zero_uv = np.zeros((3, 2), dtype=np.float32)
    t2, b2 = math3d.compute_tangents_and_binormals(
        positions, zero_uv, normals, np.array([[0, 1, 2]], dtype=np.int32), np.array([0, 1, 2])
    )
    assert np.allclose(np.linalg.norm(t2, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(b2, axis=1), 1.0, atol=1e-5)


def test_system_unit_conversion_and_scale_resolvers() -> None:
    import pytest

    from tests.mock_max_backend import MockMaxBackend

    assert abs(math3d.unit_to_meters_factor("inches", 1.0) - 0.0254) < 1e-12
    assert abs(math3d.meters_to_unit_factor("#Inches", 1.0) - (1.0 / 0.0254)) < 1e-9
    assert abs(math3d.meters_to_unit_factor("centimeters", 1.0) - 100.0) < 1e-12
    assert abs(math3d.meters_to_unit_factor("millimeters", 1.0) - 1000.0) < 1e-12
    assert abs(math3d.meters_to_unit_factor("feet", 1.0) - (1.0 / 0.3048)) < 1e-9
    assert abs(math3d.unit_to_meters_factor("meters", 1.0) - 1.0) < 1e-12
    assert abs(math3d.unit_to_meters_factor("inches", 2.0) - 0.0508) < 1e-12

    with pytest.raises(ValueError):
        math3d.unit_to_meters_factor("furlongs", 1.0)
    with pytest.raises(ValueError):
        math3d.meters_to_unit_factor("inches", 0.0)

    b_in = MockMaxBackend(system_unit_type="inches", system_unit_scale=1.0)
    imp = math3d.resolve_import_scale(b_in, global_scale=1.0, auto_unit_scale=True)
    exp = math3d.resolve_export_scale(b_in, global_scale=1.0, auto_unit_scale=True)
    assert abs(imp - (1.0 / 0.0254)) < 1e-9
    assert abs(exp - 0.0254) < 1e-12
    assert abs(imp * exp - 1.0) < 1e-12

    assert math3d.resolve_import_scale(b_in, global_scale=2.0, auto_unit_scale=False) == 2.0
    assert math3d.resolve_export_scale(b_in, global_scale=0.5, auto_unit_scale=False) == 0.5

    summary = math3d.format_system_unit_summary("inches", 1.0)
    assert "Inches" in summary
    assert "39.37" in summary

