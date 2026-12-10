"""Tests for RMV2 normal decoding, 32-bit 3ds Max smoothing groups, and Edit_Normals baking/readback."""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from max_rmv2 import (
    export_rmv2,
    import_rmv2,
    materials,
    math3d,
    mesh_build,
    scene_layout,
    smoothing,
)
from max_rmv2.max_backend import LiveMaxBackend
from tests.mock_max_backend import MockMaxBackend
from tw_formats import rmv2_format as rf
from tw_formats import utils

# ---------------------------------------------------------------------------
# Geometry generators for unit tests
# ---------------------------------------------------------------------------


def _make_uv_sphere(
    stacks: int = 8,
    slices: int = 16,
    *,
    split_uv_seam: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a UV sphere with analytical unit normals."""
    verts: list[list[float]] = []
    norms: list[list[float]] = []
    tris: list[list[int]] = []

    cols = slices + 1 if split_uv_seam else slices
    for i in range(stacks + 1):
        phi = math.pi * i / stacks
        sp = math.sin(phi)
        cp = math.cos(phi)
        for j in range(cols):
            theta = 2.0 * math.pi * (j % slices) / slices
            x = sp * math.cos(theta)
            y = sp * math.sin(theta)
            z = cp
            verts.append([x, y, z])
            nlen = math.sqrt(x * x + y * y + z * z) or 1.0
            norms.append([x / nlen, y / nlen, z / nlen])

    for i in range(stacks):
        for j in range(slices):
            jn = j + 1 if split_uv_seam else (j + 1) % slices
            v00 = i * cols + j
            v01 = i * cols + jn
            v10 = (i + 1) * cols + j
            v11 = (i + 1) * cols + jn
            if i != 0:
                tris.append([v00, v10, v01])
            if i != stacks - 1:
                tris.append([v01, v10, v11])

    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(tris, dtype=np.int32),
        np.asarray(norms, dtype=np.float32),
    )


def _make_hard_24_vert_cube(scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a 24-vertex, 12-triangle cube in 3ds Max space with flat face normals."""
    s = 0.5 * float(scale)
    faces_spec = [
        (([s, -s, -s], [s, s, -s], [s, s, s], [s, -s, s]), [1.0, 0.0, 0.0]),
        (([-s, s, -s], [-s, -s, -s], [-s, -s, s], [-s, s, s]), [-1.0, 0.0, 0.0]),
        (([s, s, -s], [-s, s, -s], [-s, s, s], [s, s, s]), [0.0, 1.0, 0.0]),
        (([-s, -s, -s], [s, -s, -s], [s, -s, s], [-s, -s, s]), [0.0, -1.0, 0.0]),
        (([-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s]), [0.0, 0.0, 1.0]),
        (([s, -s, -s], [-s, -s, -s], [-s, s, -s], [s, s, -s]), [0.0, 0.0, -1.0]),
    ]
    pos: list[list[float]] = []
    nrm: list[list[float]] = []
    tris: list[list[int]] = []
    for quad, normal in faces_spec:
        base = len(pos)
        for p in quad:
            pos.append(p)
            nrm.append(normal)
        tris.append([base, base + 1, base + 2])
        tris.append([base, base + 2, base + 3])
    return (
        np.asarray(pos, dtype=np.float32),
        np.asarray(tris, dtype=np.int32),
        np.asarray(nrm, dtype=np.float32),
    )


def _make_capped_cylinder(
    segments: int = 12,
    *,
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, range, range]:
    """Capped cylinder with a split vertical UV seam on the wall and split rims on caps."""
    r = 0.5 * float(scale)
    h = 1.0 * float(scale)
    pos: list[list[float]] = []
    nrm: list[list[float]] = []
    tris: list[list[int]] = []

    # Side wall vertices (cols 0..segments; col segments coincides with col 0 -> UV seam)
    for z in (0.0, h):
        for j in range(segments + 1):
            theta = 2.0 * math.pi * (j % segments) / segments
            cx = math.cos(theta)
            sy = math.sin(theta)
            pos.append([r * cx, r * sy, z])
            nrm.append([cx, sy, 0.0])

    for j in range(segments):
        b0 = j
        b1 = j + 1
        t0 = (segments + 1) + j
        t1 = (segments + 1) + j + 1
        tris.append([b0, b1, t1])
        tris.append([b0, t1, t0])
    side_faces = range(len(tris))

    # Top cap (+Z)
    top_center = len(pos)
    pos.append([0.0, 0.0, h])
    nrm.append([0.0, 0.0, 1.0])
    top_ring_start = len(pos)
    for j in range(segments):
        theta = 2.0 * math.pi * j / segments
        pos.append([r * math.cos(theta), r * math.sin(theta), h])
        nrm.append([0.0, 0.0, 1.0])
    cap_start = len(tris)
    for j in range(segments):
        v1 = top_ring_start + j
        v2 = top_ring_start + (j + 1) % segments
        tris.append([top_center, v1, v2])

    # Bottom cap (-Z)
    bot_center = len(pos)
    pos.append([0.0, 0.0, 0.0])
    nrm.append([0.0, 0.0, -1.0])
    bot_ring_start = len(pos)
    for j in range(segments):
        theta = 2.0 * math.pi * j / segments
        pos.append([r * math.cos(theta), r * math.sin(theta), 0.0])
        nrm.append([0.0, 0.0, -1.0])
    for j in range(segments):
        v1 = bot_ring_start + j
        v2 = bot_ring_start + (j + 1) % segments
        tris.append([bot_center, v2, v1])
    cap_faces = range(cap_start, len(tris))

    return (
        np.asarray(pos, dtype=np.float32),
        np.asarray(tris, dtype=np.int32),
        np.asarray(nrm, dtype=np.float32),
        side_faces,
        cap_faces,
    )


def _shared_spatial_edges(
    pos: np.ndarray,
    tris: np.ndarray,
) -> list[tuple[int, int]]:
    """Return pairs of face indices sharing a spatial edge."""
    diag = float(np.linalg.norm(pos.max(axis=0) - pos.min(axis=0)))
    tol = max(diag * 1e-5, 1e-6)
    q = np.round(pos.astype(np.float64) / tol).astype(np.int64)
    _, sv = np.unique(q, axis=0, return_inverse=True)
    fsv = sv[tris]
    buckets: dict[tuple[int, int], list[int]] = {}
    for fi, row in enumerate(fsv):
        for a, b in ((int(row[0]), int(row[1])), (int(row[1]), int(row[2])), (int(row[2]), int(row[0]))):
            if a == b:
                continue
            key = (a, b) if a < b else (b, a)
            buckets.setdefault(key, []).append(fi)
    pairs: list[tuple[int, int]] = []
    for inc in buckets.values():
        for i in range(len(inc)):
            for j in range(i + 1, len(inc)):
                if inc[i] != inc[j]:
                    pairs.append((inc[i], inc[j]))
    return pairs


# ---------------------------------------------------------------------------
# 1. Smoothing group solver unit tests
# ---------------------------------------------------------------------------


def test_smooth_uv_sphere_single_sg_shared_and_split() -> None:
    for split in (False, True):
        pos, tris, nrm = _make_uv_sphere(split_uv_seam=split)
        sg = smoothing.compute_smoothing_groups(pos, tris, nrm)
        assert sg.dtype == np.uint32
        assert sg.shape == (len(tris),)
        uniq = np.unique(sg)
        assert len(uniq) == 1
        assert int(uniq[0]).bit_count() == 1


def test_hard_24_vert_cube_minimal_sgs() -> None:
    pos, tris, nrm = _make_hard_24_vert_cube()
    sg = smoothing.compute_smoothing_groups(pos, tris, nrm)
    assert len(set(sg.tolist())) <= 3
    assert np.all(sg != 0)
    for q in range(6):
        assert sg[q * 2] == sg[q * 2 + 1]

    for f1, f2 in _shared_spatial_edges(pos, tris):
        if f1 // 2 == f2 // 2:
            assert (int(sg[f1]) & int(sg[f2])) != 0
        else:
            assert (int(sg[f1]) & int(sg[f2])) == 0


def test_capped_cylinder_uv_seam_and_hard_caps() -> None:
    pos, tris, nrm, side_faces, cap_faces = _make_capped_cylinder(segments=12)
    sg = smoothing.compute_smoothing_groups(pos, tris, nrm)
    # Every side face shares the same SG across the split UV seam (col 0 vs col 12)
    side_sgs = {int(sg[f]) for f in side_faces}
    assert len(side_sgs) == 1
    side_sg = next(iter(side_sgs))
    assert side_sg != 0

    for c in cap_faces:
        assert int(sg[c]) != 0
        assert (int(sg[c]) & side_sg) == 0


def test_cylinder_with_vertical_hard_slit_multibit() -> None:
    segments = 12
    pos: list[list[float]] = []
    nrm: list[list[float]] = []
    tris: list[list[int]] = []

    for z in (0.0, 1.0):
        for j in range(segments + 1):
            theta = 2.0 * math.pi * (j % segments) / segments
            rad = np.array([math.cos(theta), math.sin(theta), 0.0])
            tang = np.array([-math.sin(theta), math.cos(theta), 0.0])
            if j == 0:
                n = rad * math.cos(math.radians(35.0)) + tang * math.sin(math.radians(35.0))
            elif j == segments:
                n = rad * math.cos(math.radians(35.0)) - tang * math.sin(math.radians(35.0))
            else:
                n = rad
            pos.append([0.5 * rad[0], 0.5 * rad[1], z])
            nrm.append(n.tolist())

    for j in range(segments):
        b0 = j
        b1 = j + 1
        t0 = (segments + 1) + j
        t1 = (segments + 1) + j + 1
        tris.append([b0, b1, t1])
        tris.append([b0, t1, t0])

    pos_a = np.asarray(pos, dtype=np.float32)
    tris_a = np.asarray(tris, dtype=np.int32)
    nrm_a = np.asarray(nrm, dtype=np.float32)
    sg = smoothing.compute_smoothing_groups(pos_a, tris_a, nrm_a)

    # Every quad and every smooth edge k -> k+1 (k=0..segments-2) must share an SG bit
    for j in range(segments):
        f_a, f_b = 2 * j, 2 * j + 1
        assert (int(sg[f_a]) & int(sg[f_b])) != 0
        if j < segments - 1:
            assert (int(sg[f_a]) & int(sg[2 * (j + 1)])) != 0

    # Across the hard slit between col 0 and col segments-1, SG masks must be disjoint
    left_slit_faces = (0, 1)
    right_slit_faces = (2 * (segments - 1), 2 * (segments - 1) + 1)
    for fl in left_slit_faces:
        for fr in right_slit_faces:
            assert (int(sg[fl]) & int(sg[fr])) == 0


def test_double_sided_card_disjoint_sgs() -> None:
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    tris = np.array([[0, 1, 2], [3, 5, 4]], dtype=np.int32)
    nrm = np.array(
        [[0.0, 0.0, 1.0]] * 3 + [[0.0, 0.0, -1.0]] * 3,
        dtype=np.float32,
    )
    sg = smoothing.compute_smoothing_groups(pos, tris, nrm)
    assert sg.tolist() == [1, 2] or (int(sg[0]) & int(sg[1])) == 0
    assert sg[0] != 0 and sg[1] != 0


def test_smoothing_groups_scale_invariant() -> None:
    pos_m, tris, nrm, _, _ = _make_capped_cylinder(segments=10, scale=1.0)
    sg_m = smoothing.compute_smoothing_groups(pos_m, tris, nrm)
    sg_in = smoothing.compute_smoothing_groups(
        pos_m * math3d.meters_to_unit_factor("inches", 1.0), tris, nrm
    )
    sg_mm = smoothing.compute_smoothing_groups(
        pos_m * math3d.meters_to_unit_factor("millimeters", 1.0), tris, nrm
    )
    assert np.array_equal(sg_m, sg_in)
    assert np.array_equal(sg_m, sg_mm)


def test_normal_less_geometric_fallback() -> None:
    pos_c, tris_c, _ = _make_hard_24_vert_cube()
    sg_c = smoothing.compute_smoothing_groups(pos_c, tris_c, None)
    for f1, f2 in _shared_spatial_edges(pos_c, tris_c):
        if f1 // 2 == f2 // 2:
            assert (int(sg_c[f1]) & int(sg_c[f2])) != 0
        else:
            assert (int(sg_c[f1]) & int(sg_c[f2])) == 0

    pos_s, tris_s, _ = _make_uv_sphere(stacks=10, slices=20, split_uv_seam=True)
    sg_s = smoothing.compute_smoothing_groups(pos_s, tris_s, None)
    assert len(np.unique(sg_s)) == 1
    assert sg_s[0] != 0


def test_prepare_max_normals_sanitization() -> None:
    assert mesh_build.prepare_max_normals(None) is None
    assert mesh_build.prepare_max_normals(np.zeros((0, 3), dtype=np.float32)) is None
    assert mesh_build.prepare_max_normals(np.zeros((4, 3), dtype=np.float32)) is None
    bad_all = np.array([[np.nan, 0.0, 1.0], [np.inf, 0.0, 0.0]], dtype=np.float32)
    assert mesh_build.prepare_max_normals(bad_all) is None

    mixed = np.array(
        [
            [np.nan, 1.0, 0.0],
            [0.0, np.inf, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
        ],
        dtype=np.float32,
    )
    out = mesh_build.prepare_max_normals(mixed)
    assert out is not None
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out[0], [0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(out[1], [0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(out[2], [0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(out[3], math3d.game_to_max_v([0.0, 1.0, 0.0]), atol=1e-6)


def test_sg_uint32_to_max_int32() -> None:
    assert smoothing.sg_uint32_to_max_int32(0) == 0
    assert smoothing.sg_uint32_to_max_int32(1) == 1
    assert smoothing.sg_uint32_to_max_int32(0x7FFFFFFF) == 2147483647
    assert smoothing.sg_uint32_to_max_int32(0x80000000) == -2147483648
    assert smoothing.sg_uint32_to_max_int32(0xFFFFFFFF) == -1


# ---------------------------------------------------------------------------
# 2. Single-triangle nv == nf * 3 normal-mapping regression test
# ---------------------------------------------------------------------------


def test_single_triangle_nv_equals_nl_normal_mapping(tmp_path) -> None:
    """When nv == 3 == nf * 3, reversed winding must map each vertex's own normal."""
    mesh = rf.RmvMeshData.empty(3, 0)
    mesh.positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32
    )
    n0 = utils.normalize_rows(np.array([[1.0, 0.5, 0.2]]))[0]
    n1 = utils.normalize_rows(np.array([[-0.3, 0.9, 0.4]]))[0]
    n2 = utils.normalize_rows(np.array([[0.2, -0.4, 0.85]]))[0]
    mesh.normals = np.stack([n0, n1, n2], axis=0).astype(np.float32)
    mesh.tangents = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (3, 1))
    mesh.binormals = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (3, 1))
    mesh.uv0 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    mesh.uv1 = mesh.uv0.copy()
    mesh.colours = np.ones((3, 4), dtype=np.float32)
    mesh.indices = np.array([0, 1, 2], dtype=np.uint16)

    mat = rf.WeightedMaterial(
        material_id=rf.MAT_DEFAULT,
        vertex_format=rf.VF_STATIC,
        model_name="single_tri",
    )
    rmv = rf.RmvFile(
        version=7,
        skeleton_name="",
        lods=[
            rf.RmvLod(
                camera_distance=100.0,
                lod_level=0,
                models=[rf.RmvModel(material=mat, mesh=mesh, shader_name=rf.DEFAULT_SHADER_NAME)],
            )
        ],
    )
    path = tmp_path / "single_tri.rigid_model_v2"
    path.write_bytes(rf.save(rmv))
    decoded = rf.load(path.read_bytes()).lods[0].models[0].mesh

    backend = MockMaxBackend(system_unit_type="meters", system_unit_scale=1.0)
    root, _, _ = import_rmv2.import_file(backend, str(path), {"build_materials": False})
    meshes = scene_layout.mesh_nodes_under_root(backend, root)
    assert len(meshes) == 1
    node = meshes[0]
    assert node.explicit_normals_applied is True
    assert node.normals_per_loop is False

    snap = backend.extract_mesh_snapshot(node)
    assert snap is not None
    # tris_max reversed [0, 1, 2] -> [2, 1, 0]
    assert snap["tris"].tolist() == [[2, 1, 0]]
    exp_max = utils.normalize_rows(math3d.game_to_max_points(decoded.normals))
    np.testing.assert_allclose(snap["normals"][0], exp_max[2], atol=1e-5)
    np.testing.assert_allclose(snap["normals"][1], exp_max[1], atol=1e-5)
    np.testing.assert_allclose(snap["normals"][2], exp_max[0], atol=1e-5)


# ---------------------------------------------------------------------------
# 3. RMV2 multi-format & hard-cube round-trip tests
# ---------------------------------------------------------------------------


def _build_hard_cube_rmv(vertex_format: int, version: int) -> rf.RmvFile:
    pos_max, tris_max, nrm_max = _make_hard_24_vert_cube(scale=1.0)
    pos_g = math3d.max_to_game_points(pos_max).astype(np.float32)
    nrm_g = math3d.max_to_game_points(nrm_max).astype(np.float32)
    # Reverse winding cleanly on (nf, 3) back to DirectX CW game indices
    tris_g = utils.reverse_winding(tris_max)

    nv = len(pos_g)
    wc = {rf.VF_WEIGHTED: 2, rf.VF_CINEMATIC: 4}.get(vertex_format, 0)
    mesh = rf.RmvMeshData.empty(nv, wc)
    mesh.positions = pos_g
    mesh.normals = nrm_g
    mesh.tangents = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (nv, 1))
    mesh.binormals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (nv, 1))
    mesh.uv0 = np.tile(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32), (6, 1))
    mesh.uv1 = mesh.uv0.copy()
    mesh.colours = np.ones((nv, 4), dtype=np.float32)
    mesh.indices = tris_g.ravel().astype(np.uint16)
    if wc:
        mesh.bone_indices = np.zeros((nv, wc), dtype=np.uint8)
        mesh.bone_weights = np.zeros((nv, wc), dtype=np.float32)
        mesh.bone_weights[:, 0] = 1.0

    if version in rf.SHOGUN2_VERSIONS:
        mat = rf.Shogun2Material.build(
            version=version,
            material_id=21,
            model_name="hard_cube",
            shader_name="rigid_default",
            texture_paths=("tex/diff.dds",),
            bone_index=-1,
            texture_slots=1,
        )
        mat.vertex_format = vertex_format
    else:
        mat = rf.WeightedMaterial(
            material_id=rf.MAT_DEFAULT if vertex_format != rf.VF_CINEMATIC else rf.MAT_WEIGHTED,
            vertex_format=vertex_format,
            model_name="hard_cube",
        )
    model = rf.RmvModel(
        material=mat,
        mesh=mesh,
        shader_name=getattr(mat, "shader_name", rf.DEFAULT_SHADER_NAME) or rf.DEFAULT_SHADER_NAME,
    )
    return rf.RmvFile(
        version=version,
        skeleton_name="",
        lods=[rf.RmvLod(camera_distance=100.0, lod_level=0, models=[model])],
    )


@pytest.mark.parametrize(
    "vertex_format,version,expect_explicit",
    [
        (rf.VF_STATIC, 7, True),
        (rf.VF_WEIGHTED, 7, True),
        (rf.VF_CINEMATIC, 8, True),
        (rf.VF_S2_STATIC_NO_UV2, 3, True),
        (rf.VF_COLLISION, 7, True),
        (rf.VF_CUSTOM_TERRAIN, 7, True),
        (rf.VF_VEGETATION, 7, True),
        (rf.VF_SWAY, 7, True),
        (rf.VF_POSITION16, 7, False),
    ],
)
def test_rmv2_vertex_formats_normals_and_smoothing_groups(
    tmp_path, vertex_format: int, version: int, expect_explicit: bool
) -> None:
    rmv = _build_hard_cube_rmv(vertex_format, version)
    src = tmp_path / f"cube_{vertex_format}_v{version}.rigid_model_v2"
    src.write_bytes(rf.save(rmv))
    decoded_rmv = rf.load(src.read_bytes())
    dec_mesh = decoded_rmv.lods[0].models[0].mesh

    backend = MockMaxBackend(system_unit_type="inches", system_unit_scale=1.0)
    root, stats, _ = import_rmv2.import_file(backend, str(src), {"build_materials": False})
    assert stats["meshes"] == 1
    meshes = scene_layout.mesh_nodes_under_root(backend, root)
    assert len(meshes) == 1
    node = meshes[0]

    assert node.explicit_normals_applied is expect_explicit
    assert node.smoothing_groups is not None
    # Both triangles of every quad share an SG; 90-degree edges are separated
    for q in range(6):
        assert node.smoothing_groups[q * 2] == node.smoothing_groups[q * 2 + 1]
    for f1, f2 in _shared_spatial_edges(node.positions, node.tris):
        if f1 // 2 != f2 // 2:
            assert (int(node.smoothing_groups[f1]) & int(node.smoothing_groups[f2])) == 0

    snap = backend.extract_mesh_snapshot(node)
    assert snap is not None
    # Compare extracted loop normals against Max-space geometric face normals
    p = snap["positions"].astype(np.float64)
    f = snap["tris"]
    fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True)
    fn_loops = np.repeat(fn, 3, axis=0)
    dots = np.sum(snap["normals"].astype(np.float64) * fn_loops, axis=1)
    assert np.all(dots > 0.99)

    if expect_explicit:
        expected_max = utils.normalize_rows(math3d.game_to_max_points(dec_mesh.normals))
        np.testing.assert_allclose(
            snap["normals"], expected_max[snap["loop_vidx"]], atol=0.025
        )


@pytest.mark.parametrize("unit_type", ["meters", "inches"])
def test_hard_cube_rmv2_roundtrip_preserves_normals_and_sgs(
    tmp_path, unit_type: str
) -> None:
    rmv = _build_hard_cube_rmv(rf.VF_STATIC, 7)
    src = tmp_path / f"cube_{unit_type}.rigid_model_v2"
    src.write_bytes(rf.save(rmv))
    expected_dec = rf.load(src.read_bytes()).lods[0].models[0].mesh

    backend = MockMaxBackend(system_unit_type=unit_type, system_unit_scale=1.0)
    root, _, _ = import_rmv2.import_file(backend, str(src), {"build_materials": False})
    dst = tmp_path / f"cube_{unit_type}_out.rigid_model_v2"
    backend.set_selection([root])
    export_rmv2.export_file(backend, str(dst), {"version": 7})

    out_rmv = rf.load(dst.read_bytes())
    out_mesh = out_rmv.lods[0].models[0].mesh
    # Every exported triangle normal aligns with its original cube face normal
    assert len(out_mesh.indices) == len(expected_dec.indices)
    out_tris = out_mesh.indices.reshape(-1, 3)
    in_tris = expected_dec.indices.reshape(-1, 3)
    # Match by face centroids so vertex re-welding order doesn't matter
    in_centers = expected_dec.positions[in_tris].mean(axis=1)
    out_centers = out_mesh.positions[out_tris].mean(axis=1)
    for fi in range(len(out_tris)):
        match = int(np.argmin(np.linalg.norm(in_centers - out_centers[fi], axis=1)))
        in_face_n = expected_dec.normals[in_tris[match]].mean(axis=0)
        in_face_n /= np.linalg.norm(in_face_n)
        for ci in range(3):
            np.testing.assert_allclose(
                out_mesh.normals[out_tris[fi, ci]], in_face_n, atol=0.025
            )


def test_import_rmv2_normal_and_sg_options_toggle(tmp_path) -> None:
    rmv = _build_hard_cube_rmv(rf.VF_STATIC, 7)
    src = tmp_path / "opts_cube.rigid_model_v2"
    src.write_bytes(rf.save(rmv))

    backend = MockMaxBackend(system_unit_type="meters", system_unit_scale=1.0)
    root, _, _ = import_rmv2.import_file(
        backend,
        str(src),
        {
            "build_materials": False,
            "create_smoothing_groups": False,
            "import_explicit_normals": False,
        },
    )
    node = scene_layout.mesh_nodes_under_root(backend, root)[0]
    assert node.smoothing_groups is not None
    assert np.all(node.smoothing_groups == 0)
    assert node.explicit_normals_applied is False


# ---------------------------------------------------------------------------
# 4. Simulated LiveMaxBackend + fake pymxs runtime tests
# ---------------------------------------------------------------------------


class _FakePoint3:
    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)


class _FakeMatrix3:
    def __init__(self, r1=None, r2=None, r3=None, r4=None) -> None:
        self.row1 = r1 or _FakePoint3(1.0, 0.0, 0.0)
        self.row2 = r2 or _FakePoint3(0.0, 1.0, 0.0)
        self.row3 = r3 or _FakePoint3(0.0, 0.0, 1.0)
        self.row4 = r4 or _FakePoint3(0.0, 0.0, 0.0)


class _FakeBitArray:
    def __init__(self, indices: list[int] | None = None) -> None:
        self.indices: list[int] = list(indices or [])


class _FakeName:
    def __init__(self, value: str) -> None:
        self.raw = value
        self.value = value.lower()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeName) and self.value == other.value

    def __str__(self) -> str:
        return self.raw


class _FakeNode:
    def __init__(self, name: str, verts=None, faces=None, handle: int = 1) -> None:
        self.name = name
        self.verts = list(verts or [])
        self.faces = list(faces or [])
        self.transform = _FakeMatrix3()
        self.parent = None
        self.children: list[_FakeNode] = []
        self.modifiers: list[object] = []
        self.smooth_groups: dict[int, int] = {}
        self.fallback_vertex_normals: dict[int, tuple[float, float, float]] = {}
        # Baked MeshNormalSpec: (face_1based, corner_1based) -> tuple[float, float, float]
        self.baked_corner_normals: dict[tuple[int, int], tuple[float, float, float]] = {}
        self.is_poly: bool = False
        self.material: object = None
        self.valid = True
        self.inode = SimpleNamespace(handle=handle)

    @property
    def mesh(self) -> _FakeNode:
        return self

    @mesh.setter
    def mesh(self, other: _FakeNode) -> None:
        self.verts = list(other.verts)
        self.faces = list(other.faces)
        self.smooth_groups = dict(other.smooth_groups)
        self.baked_corner_normals = dict(other.baked_corner_normals)
        self.fallback_vertex_normals = dict(other.fallback_vertex_normals)


class _FakeEditNormals:
    def __init__(self, rt: _FakeMaxRuntime) -> None:
        self._rt = rt
        self.attached_node: _FakeNode | None = None
        self.initialized = False
        self.broken = False
        self.num_normals = 0
        self.nid_vectors: dict[int, tuple[float, float, float]] = {}
        self.nid_explicit: dict[int, bool] = {}
        self.nid_specified: dict[int, bool] = {}
        self.corner_to_nid: dict[tuple[int, int], int] = {}
        self.corner_specified: dict[tuple[int, int], bool] = {}
        self.rebuild_calls = 0
        self.specify_calls: list[list[int]] = []
        self.make_explicit_calls: list[list[int]] = []
        self.set_normal_calls: list[tuple[int, tuple[float, float, float]]] = []
        self.set_explicit_calls: list[tuple[int, bool]] = []
        self.set_face_spec_calls: list[tuple[int, int, bool]] = []

    def _bind(self, node: _FakeNode, *, from_mod_panel: bool) -> None:
        self.attached_node = node
        if (
            from_mod_panel
            and not self._rt.headless_no_normals
            and self._rt.task_mode == _FakeName("modify")
            and node in self._rt.selection
        ):
            self._init_from_node(node)

    def _init_from_node(self, node: _FakeNode) -> None:
        self.initialized = True
        nf = len(node.faces)
        if node.baked_corner_normals:
            # Expose already-baked corner normals on a fresh Edit_Normals (readback path)
            next_nid = 1
            for f1 in range(1, nf + 1):
                for c1 in range(1, 4):
                    nid = next_nid
                    next_nid += 1
                    self.corner_to_nid[(f1, c1)] = nid
                    self.corner_specified[(f1, c1)] = True
                    vec = node.baked_corner_normals[(f1, c1)]
                    self.nid_vectors[nid] = vec
                    self.nid_explicit[nid] = True
                    self.nid_specified[nid] = True
            self.num_normals = next_nid - 1
            return

        # Group corners by (vertex_id, smooth_group) just like 3ds Max
        key_to_nid: dict[tuple[int, int], int] = {}
        next_nid = 1
        for f1, face in enumerate(node.faces, start=1):
            sg = node.smooth_groups.get(f1, 0)
            v_indices = (int(face.x), int(face.y), int(face.z))
            for c1, vi in enumerate(v_indices, start=1):
                key = (vi, sg) if sg != 0 else (vi, -f1)
                if key not in key_to_nid:
                    key_to_nid[key] = next_nid
                    self.nid_vectors[next_nid] = (0.0, 0.0, 1.0)
                    self.nid_explicit[next_nid] = False
                    self.nid_specified[next_nid] = False
                    next_nid += 1
                nid = key_to_nid[key]
                self.corner_to_nid[(f1, c1)] = nid
                self.corner_specified[(f1, c1)] = False
        self.num_normals = next_nid - 1

    def GetNumNormals(self, node=None) -> int:
        _ = node
        return self.num_normals if self.initialized else 0

    def RebuildNormals(self, node=None) -> None:
        self.rebuild_calls += 1
        if not self._rt.headless_no_normals and node is not None:
            self._init_from_node(node)

    def Break(self, selection=None, node=None) -> bool:
        _ = selection, node
        self.broken = True
        assert self.attached_node is not None
        nf = len(self.attached_node.faces)
        next_nid = 1
        new_map: dict[tuple[int, int], int] = {}
        new_vecs: dict[int, tuple[float, float, float]] = {}
        new_exp: dict[int, bool] = {}
        new_spec: dict[int, bool] = {}
        for f1 in range(1, nf + 1):
            for c1 in range(1, 4):
                old_nid = self.corner_to_nid[(f1, c1)]
                new_map[(f1, c1)] = next_nid
                new_vecs[next_nid] = self.nid_vectors[old_nid]
                new_exp[next_nid] = False
                new_spec[next_nid] = False
                next_nid += 1
        self.corner_to_nid = new_map
        self.nid_vectors = new_vecs
        self.nid_explicit = new_exp
        self.nid_specified = new_spec
        self.num_normals = next_nid - 1
        return True

    def Specify(self, selection=None, node=None) -> bool:
        _ = node
        ids = list(selection.indices) if isinstance(selection, _FakeBitArray) else []
        self.specify_calls.append(ids)
        for nid in ids:
            self.nid_specified[nid] = True
        return True

    def MakeExplicit(self, selection=None, node=None) -> bool:
        _ = node
        ids = list(selection.indices) if isinstance(selection, _FakeBitArray) else []
        self.make_explicit_calls.append(ids)
        for nid in ids:
            self.nid_specified[nid] = True
            self.nid_explicit[nid] = True
        return True

    def GetNormalID(self, face: int, corner: int, node=None) -> int:
        _ = node
        return self.corner_to_nid[(int(face), int(corner))]

    def SetFaceNormalSpecified(
        self, face: int, corner: int, *, specified: bool = True, node=None
    ) -> None:
        # Keyword-only `specified` enforces the exact MAXScript signature!
        _ = node
        val = bool(specified)
        self.corner_specified[(int(face), int(corner))] = val
        self.set_face_spec_calls.append((int(face), int(corner), val))

    def SetNormal(self, nid: int, value: _FakePoint3, node=None) -> None:
        _ = node
        tup = value.as_tuple()
        self.nid_vectors[int(nid)] = tup
        self.set_normal_calls.append((int(nid), tup))

    def SetNormalExplicit(self, nid: int, explicit: bool = True, node=None) -> None:
        _ = node
        val = bool(explicit)
        self.nid_explicit[int(nid)] = val
        self.set_explicit_calls.append((int(nid), val))

    def GetNormal(self, nid: int, node=None) -> _FakePoint3:
        _ = node
        x, y, z = self.nid_vectors[int(nid)]
        return _FakePoint3(x, y, z)


class _FakeMaxRuntime:
    def __init__(
        self,
        *,
        headless_no_normals: bool = False,
        renderer_name: str = "Arnold",
    ) -> None:
        self.headless_no_normals = headless_no_normals
        self.task_mode = _FakeName("create")
        self.selection: list[_FakeNode] = []
        self.objects: list[_FakeNode] = []
        self._next_handle = 1
        self.set_sg_calls: list[tuple[int, int]] = []
        self.set_normal_calls: list[tuple[int, tuple[float, float, float]]] = []
        self.collapse_calls: int = 0
        self.convert_calls: int = 0
        self.convert_poly_calls: int = 0
        self.update_calls: int = 0
        self.task_mode_history: list[str] = []
        self.last_edit_normals: _FakeEditNormals | None = None
        self.renderers = SimpleNamespace(
            current=SimpleNamespace(class_name=renderer_name),
        )
        self.show_texture_calls: list[tuple[object, bool]] = []

        self.meshop = SimpleNamespace(
            setNumMaps=lambda *a, **kw: None,
            setMapSupport=lambda *a, **kw: None,
            setNumMapVerts=lambda *a, **kw: None,
            setNumMapFaces=lambda *a, **kw: None,
            setMapVert=lambda *a, **kw: None,
            setMapFace=lambda *a, **kw: None,
            getMapSupport=lambda *a, **kw: False,
            getNumMapVerts=lambda *a, **kw: 0,
            getMapVert=lambda *a, **kw: _FakePoint3(),
            getMapFace=lambda *a, **kw: _FakePoint3(1, 1, 1),
        )
        self.modPanel = SimpleNamespace(
            addModToSelection=self._add_mod_to_selection,
            setCurrentObject=lambda mod: None,
        )
        self.Skin = type("Skin", (), {})
        self.Point3 = _FakePoint3
        self.Matrix3 = _FakeMatrix3
        self.Name = _FakeName

    def _add_mod_to_selection(self, mod: object) -> None:
        if not self.selection:
            raise RuntimeError("No selection")
        node = self.selection[0]
        node.modifiers.append(mod)
        if isinstance(mod, _FakeEditNormals):
            self.last_edit_normals = mod
            mod._bind(node, from_mod_panel=True)

    def addModifier(self, node: _FakeNode, mod: object) -> None:
        node.modifiers.append(mod)
        if isinstance(mod, _FakeEditNormals):
            self.last_edit_normals = mod
            mod._bind(node, from_mod_panel=False)

    def deleteModifier(self, node: _FakeNode, mod: object) -> None:
        if mod in node.modifiers:
            node.modifiers.remove(mod)

    def Edit_Normals(self) -> _FakeEditNormals:
        return _FakeEditNormals(self)

    def Editable_Mesh(self) -> _FakeNode:
        n = _FakeNode("tmp", handle=self._next_handle)
        self._next_handle += 1
        return n

    def mesh(self, vertices, faces, name: str = "mesh") -> _FakeNode:
        n = _FakeNode(name, verts=vertices, faces=faces, handle=self._next_handle)
        self._next_handle += 1
        self.objects.append(n)
        return n

    def select(self, nodes) -> None:
        if isinstance(nodes, list):
            self.selection = list(nodes)
        else:
            self.selection = [nodes]

    def clearSelection(self) -> None:
        self.selection = []

    def getCommandPanelTaskMode(self) -> _FakeName:
        return self.task_mode

    def setCommandPanelTaskMode(self, mode: _FakeName) -> None:
        self.task_mode = mode
        self.task_mode_history.append(mode.value)

    def execute(self, script: str) -> _FakeBitArray:
        assert script.startswith("#{1..") and script.endswith("}")
        n = int(script[5:-1])
        return _FakeBitArray(list(range(1, n + 1)))

    def setFaceSmoothGroup(self, node: _FakeNode, face_1: int, sg_int32: int) -> None:
        node.smooth_groups[int(face_1)] = int(sg_int32)
        self.set_sg_calls.append((int(face_1), int(sg_int32)))

    def setNormal(self, node: _FakeNode, vert_1: int, value: _FakePoint3) -> None:
        tup = value.as_tuple()
        node.fallback_vertex_normals[int(vert_1)] = tup
        self.set_normal_calls.append((int(vert_1), tup))

    def collapseStack(self, node: _FakeNode) -> None:
        self.collapse_calls += 1
        for mod in node.modifiers:
            if isinstance(mod, _FakeEditNormals):
                nf = len(node.faces)
                for f1 in range(1, nf + 1):
                    for c1 in range(1, 4):
                        if mod.corner_specified.get((f1, c1), False):
                            nid = mod.corner_to_nid[(f1, c1)]
                            if mod.nid_explicit.get(nid, False):
                                node.baked_corner_normals[(f1, c1)] = mod.nid_vectors[nid]
        node.modifiers.clear()

    def convertToMesh(self, node: _FakeNode) -> None:
        self.convert_calls += 1
        self.collapseStack(node)
        node.is_poly = False

    def convertToPoly(self, node: _FakeNode) -> None:
        self.convert_poly_calls += 1
        self.collapseStack(node)
        node.is_poly = True

    def classOf(self, obj: object) -> _FakeName:
        if isinstance(obj, _FakeNode):
            return _FakeName("Editable_Poly" if obj.is_poly else "Editable_Mesh")
        if hasattr(obj, "class_name"):
            return _FakeName(str(obj.class_name))
        return _FakeName(type(obj).__name__)

    def getFaceSmoothGroup(self, node: _FakeNode, face_1: int) -> int:
        return int(node.smooth_groups.get(int(face_1), 0))

    def BitmapTexture(self, **kwargs) -> SimpleNamespace:
        return SimpleNamespace(class_name="Bitmaptexture", **kwargs)

    def Normal_Bump(self, **kwargs) -> SimpleNamespace:
        return SimpleNamespace(class_name="Normal_Bump", **kwargs)

    def PhysicalMaterial(self, **kwargs) -> SimpleNamespace:
        return SimpleNamespace(class_name="PhysicalMaterial", **kwargs)

    def Standardmaterial(self, **kwargs) -> SimpleNamespace:
        return SimpleNamespace(class_name="Standardmaterial", **kwargs)

    def showTextureMap(self, mat: object, flag: bool = True) -> None:
        self.show_texture_calls.append((mat, bool(flag)))

    def update(self, node: _FakeNode) -> None:
        _ = node
        self.update_calls += 1

    def snapshotAsMesh(self, node: _FakeNode) -> _FakeNode:
        snap = _FakeNode(node.name + "_snap", verts=node.verts, faces=node.faces, handle=9999)
        snap.smooth_groups = dict(node.smooth_groups)
        snap.baked_corner_normals = dict(node.baked_corner_normals)
        snap.fallback_vertex_normals = dict(node.fallback_vertex_normals)
        return snap

    def getNumVerts(self, node: _FakeNode) -> int:
        return len(node.verts)

    def getNumFaces(self, node: _FakeNode) -> int:
        return len(node.faces)

    def getVert(self, node: _FakeNode, idx_1: int) -> _FakePoint3:
        return node.verts[int(idx_1) - 1]

    def getFace(self, node: _FakeNode, idx_1: int) -> _FakePoint3:
        return node.faces[int(idx_1) - 1]

    def getNormal(self, node: _FakeNode, idx_1: int) -> _FakePoint3:
        x, y, z = node.fallback_vertex_normals.get(int(idx_1), (0.0, 0.0, 1.0))
        return _FakePoint3(x, y, z)

    def isValidNode(self, node: _FakeNode) -> bool:
        return bool(node.valid)

    def delete(self, node: _FakeNode) -> None:
        node.valid = False
        if node in self.objects:
            self.objects.remove(node)


def _install_fake_backend(
    monkeypatch,
    *,
    headless_no_normals: bool = False,
    renderer_name: str = "Arnold",
):
    rt = _FakeMaxRuntime(
        headless_no_normals=headless_no_normals,
        renderer_name=renderer_name,
    )
    fake_pymxs = types.ModuleType("pymxs")
    fake_pymxs.runtime = rt  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pymxs", fake_pymxs)
    return LiveMaxBackend(), rt


def test_live_backend_interactive_sgs_and_edit_normals(monkeypatch) -> None:
    backend, rt = _install_fake_backend(monkeypatch)
    prev_dummy = _FakeNode("existing_sel", handle=42)
    rt.select([prev_dummy])

    pos, tris, nrm = _make_hard_24_vert_cube()
    # Include bit 31 smoothing group to test uint32 -> signed int32 conversion
    sg = np.array([0x80000000] + [1] * (len(tris) - 1), dtype=np.uint32)
    node = backend.create_mesh_node(
        name="cube",
        positions=pos,
        tris=tris,
        normals=nrm,
        smoothing_groups=sg,
    )

    # Signed int32 for SG bit 31
    assert rt.set_sg_calls[0] == (1, -2147483648)
    assert node.smooth_groups[1] == -2147483648
    # Command panel switched to #modify and restored back to #create
    assert rt.task_mode_history[0] == "modify"
    assert rt.task_mode == _FakeName("create")
    assert rt.selection == [prev_dummy]

    en = rt.last_edit_normals
    assert en is not None
    assert en.specify_calls and en.make_explicit_calls
    assert len(en.set_face_spec_calls) == len(tris) * 3
    assert all(spec is True for _, _, spec in en.set_face_spec_calls)
    assert rt.collapse_calls == 1
    assert rt.update_calls >= 2
    assert len(node.baked_corner_normals) == len(tris) * 3


def test_live_backend_partial_degenerate_normal_leaves_unspecified(monkeypatch) -> None:
    backend, rt = _install_fake_backend(monkeypatch)
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    tris = np.array([[0, 1, 2]], dtype=np.int32)
    nrm = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32)

    node = backend.create_mesh_node("tri_deg", pos, tris, normals=nrm)
    en = rt.last_edit_normals
    assert en is not None
    # Vertex 0 is (0,0,0) -> corner (1, 1) must be specified=False and never write [0,0,0]
    assert en.corner_specified[(1, 1)] is False
    assert en.corner_specified[(1, 2)] is True
    assert en.corner_specified[(1, 3)] is True
    for _, vec in en.set_normal_calls:
        assert math.sqrt(vec[0] ** 2 + vec[1] ** 2 + vec[2] ** 2) > 0.99
    assert (1, 1) not in node.baked_corner_normals
    assert (1, 2) in node.baked_corner_normals


def test_live_backend_single_triangle_nv_equals_nl(monkeypatch) -> None:
    backend, _ = _install_fake_backend(monkeypatch)
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    tris = np.array([[2, 1, 0]], dtype=np.int32)
    n0 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    n1 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    n2 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    nrm = np.stack([n0, n1, n2], axis=0)

    node = backend.create_mesh_node("single_nv3", pos, tris, normals=nrm)
    # Corner 1 uses vertex 2 -> n2; corner 3 uses vertex 0 -> n0
    np.testing.assert_allclose(node.baked_corner_normals[(1, 1)], n2, atol=1e-6)
    np.testing.assert_allclose(node.baked_corner_normals[(1, 2)], n1, atol=1e-6)
    np.testing.assert_allclose(node.baked_corner_normals[(1, 3)], n0, atol=1e-6)


def test_live_backend_headless_set_normal_fallback(monkeypatch) -> None:
    backend, rt = _install_fake_backend(monkeypatch, headless_no_normals=True)
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    tris = np.array([[0, 1, 2]], dtype=np.int32)
    nrm = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    node = backend.create_mesh_node("headless", pos, tris, normals=nrm)
    assert rt.last_edit_normals is not None
    assert rt.last_edit_normals.rebuild_calls == 1
    assert not node.modifiers
    assert len(rt.set_normal_calls) == 3
    np.testing.assert_allclose(node.fallback_vertex_normals[1], (1.0, 0.0, 0.0), atol=1e-6)
    np.testing.assert_allclose(node.fallback_vertex_normals[2], (0.0, 1.0, 0.0), atol=1e-6)
    np.testing.assert_allclose(node.fallback_vertex_normals[3], (0.0, 0.0, 1.0), atol=1e-6)


def test_live_backend_extract_mesh_snapshot_explicit_and_fallback(monkeypatch) -> None:
    backend, rt = _install_fake_backend(monkeypatch, headless_no_normals=False)
    pos, tris, nrm = _make_hard_24_vert_cube()
    node = backend.create_mesh_node("snap_cube", pos, tris, normals=nrm)

    snap = backend.extract_mesh_snapshot(node)
    assert snap is not None
    assert rt.last_edit_normals is not None
    assert rt.last_edit_normals.num_normals == len(tris) * 3
    np.testing.assert_allclose(snap["normals"], nrm[tris.ravel()], atol=1e-6)
    assert rt.task_mode == _FakeName("create")

    # Headless readback fallback uses rt.getNormal cleanly
    rt.headless_no_normals = True
    node.fallback_vertex_normals = {vi + 1: tuple(map(float, nrm[vi])) for vi in range(len(pos))}
    snap_fb = backend.extract_mesh_snapshot(node)
    assert snap_fb is not None
    np.testing.assert_allclose(snap_fb["normals"], nrm[tris.ravel()], atol=1e-6)
    assert rt.task_mode == _FakeName("create")


# ---------------------------------------------------------------------------
# 5. Beech RMV2 normals/SGs, Editable Poly conversion, and Scanline materials
# ---------------------------------------------------------------------------


def _max_coincident_normal_angle_deg(pos: np.ndarray, nrm: np.ndarray) -> float:
    buckets: dict[tuple[int, int, int], list[np.ndarray]] = {}
    q = np.round(pos.astype(np.float64) * 1e5).astype(np.int64)
    for vi in range(len(pos)):
        key = (int(q[vi, 0]), int(q[vi, 1]), int(q[vi, 2]))
        vec = nrm[vi].astype(np.float64)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            buckets.setdefault(key, []).append(vec / norm)
    max_deg = 0.0
    for vecs in buckets.values():
        if len(vecs) < 2:
            continue
        base = vecs[0]
        for other in vecs[1:]:
            dot = max(-1.0, min(1.0, float(np.dot(base, other))))
            deg = math.degrees(math.acos(dot))
            max_deg = max(max_deg, deg)
    return max_deg


def test_beech_a_all_lods_subobjects_normals_and_smoothing_groups() -> None:
    beech_path = (
        Path(__file__).resolve().parent / "Rome_2_Vegetation_Beech" / "beech_a.rigid_model_v2"
    )
    assert beech_path.is_file()
    raw_rmv = rf.load(beech_path.read_bytes())

    # Confirm in the raw RMV2 asset why LOD0 subobjects get SG {1}:
    # LOD0[0] has continuous normals across all UV seam splits (< 0.1 deg),
    # and LOD0[1] leaf cards share continuous canopy normals (0.0 deg),
    # whereas LOD1[0] and LOD2[0] contain hard normal creases (~180 deg).
    assert _max_coincident_normal_angle_deg(
        raw_rmv.lods[0].models[0].mesh.positions,
        raw_rmv.lods[0].models[0].mesh.normals,
    ) < 0.1
    assert _max_coincident_normal_angle_deg(
        raw_rmv.lods[0].models[1].mesh.positions,
        raw_rmv.lods[0].models[1].mesh.normals,
    ) < 0.1
    assert _max_coincident_normal_angle_deg(
        raw_rmv.lods[1].models[0].mesh.positions,
        raw_rmv.lods[1].models[0].mesh.normals,
    ) > 150.0
    assert _max_coincident_normal_angle_deg(
        raw_rmv.lods[2].models[0].mesh.positions,
        raw_rmv.lods[2].models[0].mesh.normals,
    ) > 150.0

    backend = MockMaxBackend(system_unit_type="inches", system_unit_scale=1.0)
    root, stats, _ = import_rmv2.import_file(
        backend,
        str(beech_path),
        {
            "import_lods": "ALL",
            "build_materials": False,
            "create_smoothing_groups": True,
            "import_explicit_normals": True,
        },
    )
    assert stats["meshes"] == 7
    lod_pairs = scene_layout.lod_children(backend, root)
    assert len(lod_pairs) == 4

    expected_face_counts = {
        (0, 0): 1719,
        (0, 1): 952,
        (1, 0): 1033,
        (1, 1): 953,
        (2, 0): 386,
        (2, 1): 952,
        (3, 0): 2,
    }
    expected_multi_sg = {(1, 0): 5, (2, 0): 7}

    for lod_idx, lod_node in lod_pairs:
        meshes = scene_layout.mesh_nodes_under_root(backend, lod_node)
        assert len(meshes) == len(raw_rmv.lods[lod_idx].models)
        for sub_idx, node in enumerate(meshes):
            dec_mesh = raw_rmv.lods[lod_idx].models[sub_idx].mesh
            nf = len(node.tris)
            assert nf == expected_face_counts[(lod_idx, sub_idx)]
            sgs = node.smoothing_groups
            assert sgs is not None and len(sgs) == nf
            unique_sgs = {int(v) for v in sgs}
            assert 0 not in unique_sgs

            has_normals = (
                dec_mesh.normals is not None
                and len(dec_mesh.normals) == len(dec_mesh.positions)
                and bool(np.any(np.linalg.norm(dec_mesh.normals, axis=1) > 1e-6))
            )
            assert node.explicit_normals_applied is has_normals

            snap = backend.extract_mesh_snapshot(node)
            assert snap is not None
            if has_normals:
                expected_max = utils.normalize_rows(math3d.game_to_max_points(dec_mesh.normals))
                np.testing.assert_allclose(
                    snap["normals"], expected_max[snap["loop_vidx"]], atol=0.025
                )

            if (lod_idx, sub_idx) in expected_multi_sg:
                assert len(unique_sgs) == expected_multi_sg[(lod_idx, sub_idx)]
                assert max(v.bit_count() for v in unique_sgs) <= 2
            else:
                assert unique_sgs == {1}


def test_beech_a_editable_poly_and_scanline_standard_materials() -> None:
    beech_path = (
        Path(__file__).resolve().parent / "Rome_2_Vegetation_Beech" / "beech_a.rigid_model_v2"
    )
    backend_scan = MockMaxBackend(
        system_unit_type="inches",
        system_unit_scale=1.0,
        renderer_name="Default_Scanline_Renderer",
    )
    assert backend_scan.is_scanline_renderer() is True

    root_scan, stats_scan, _ = import_rmv2.import_file(
        backend_scan,
        str(beech_path),
        {
            "import_lods": "ALL",
            "build_materials": True,
            "import_as_editable_poly": True,
        },
    )
    assert stats_scan["meshes"] == 7
    scan_meshes = scene_layout.mesh_nodes_under_root(backend_scan, root_scan)
    assert len(scan_meshes) == 7
    for node in scan_meshes:
        assert node.mesh_type == "EDITABLE_POLY"
        assert node.smoothing_groups is not None
        assert len(node.smoothing_groups) == len(node.tris)
        assert node.material is not None
        assert node.material["material_type"] == "STANDARD"

    backend_arnold = MockMaxBackend(
        system_unit_type="inches",
        system_unit_scale=1.0,
        renderer_name="Arnold",
    )
    assert backend_arnold.is_scanline_renderer() is False
    root_arn, _, _ = import_rmv2.import_file(
        backend_arnold,
        str(beech_path),
        {
            "import_lods": "FIRST",
            "build_materials": True,
            "import_as_editable_poly": False,
        },
    )
    arn_meshes = scene_layout.mesh_nodes_under_root(backend_arnold, root_arn)
    assert len(arn_meshes) == 2
    for node in arn_meshes:
        assert node.mesh_type == "EDITABLE_MESH"
        assert node.material is not None
        assert node.material["material_type"] == "PHYSICAL"


def test_live_backend_editable_poly_preserves_sgs_and_normals(monkeypatch) -> None:
    backend, rt = _install_fake_backend(monkeypatch)
    pos, tris, nrm = _make_hard_24_vert_cube()
    sgs = smoothing.compute_smoothing_groups(pos, tris, nrm)

    node = backend.create_mesh_node(
        "poly_cube",
        pos,
        tris,
        normals=nrm,
        smoothing_groups=sgs,
        import_as_editable_poly=True,
    )
    assert node.is_poly is True
    assert rt.convert_poly_calls == 1
    assert str(rt.classOf(node)) == "Editable_Poly"
    assert len(node.smooth_groups) == len(tris)
    assert {node.smooth_groups[i + 1] for i in range(len(tris))} == {int(v) for v in sgs}

    snap = backend.extract_mesh_snapshot(node)
    assert snap is not None
    np.testing.assert_allclose(snap["normals"], nrm[tris.ravel()], atol=1e-6)
    assert rt.task_mode == _FakeName("create")


def test_live_backend_scanline_standard_vs_arnold_physical_material(monkeypatch, tmp_path) -> None:
    tex_paths = {}
    for slot in ("diff", "norm", "spec", "gloss", "mask"):
        p = tmp_path / f"{slot}.dds"
        p.write_bytes(b"DDS ")
        tex_paths[slot] = str(p)

    # Scanline renderer -> Standardmaterial (Standard Legacy)
    scan_backend, scan_rt = _install_fake_backend(
        monkeypatch, renderer_name="Default_Scanline_Renderer"
    )
    assert scan_backend.get_active_renderer_name() == "Default_Scanline_Renderer"
    assert scan_backend.is_scanline_renderer() is True

    tex_list = [
        (0, "diff.dds"),
        (1, "norm.dds"),
        (11, "spec.dds"),
        (12, "gloss.dds"),
        (3, "mask.dds"),
    ]
    mat_scan = materials.build_material(
        scan_backend,
        "beech_bark_scan",
        tex_list,
        alpha_mode="TRANSPARENT",
        texture_root=str(tmp_path),
    )
    assert mat_scan is not None
    assert mat_scan.class_name == "Standardmaterial"
    assert mat_scan.diffuseMap.filename == tex_paths["diff"]
    assert mat_scan.specularMap.filename == tex_paths["spec"]
    assert mat_scan.glossinessMap.filename == tex_paths["gloss"]
    assert mat_scan.opacityMap.filename == tex_paths["diff"]
    assert mat_scan.opacityMap.monoOutput == 1
    assert mat_scan.twoSided is True
    assert mat_scan.bumpMap.class_name == "Normal_Bump"
    assert mat_scan.bumpMap.normal_map.filename == tex_paths["norm"]
    assert mat_scan.bumpMapAmount == 100.0
    assert mat_scan.showInViewport is True
    assert (mat_scan, True) in scan_rt.show_texture_calls

    # Arnold renderer -> PhysicalMaterial
    arn_backend, arn_rt = _install_fake_backend(monkeypatch, renderer_name="Arnold")
    assert arn_backend.get_active_renderer_name() == "Arnold"
    assert arn_backend.is_scanline_renderer() is False

    mat_arn = materials.build_material(
        arn_backend,
        "beech_bark_arn",
        tex_list,
        alpha_mode="TRANSPARENT",
        texture_root=str(tmp_path),
    )
    assert mat_arn is not None
    assert mat_arn.class_name == "PhysicalMaterial"
    assert (mat_arn, True) in arn_rt.show_texture_calls

