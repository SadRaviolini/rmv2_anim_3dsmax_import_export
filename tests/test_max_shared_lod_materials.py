"""Tests for assumption-free shared Multi/Sub-Object & single material deduplication across LODs."""

from __future__ import annotations

import contextlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from max_rmv2 import import_arm, import_rmv2, materials
from max_rmv2.max_backend import LiveMaxBackend
from tests.mock_max_backend import MockMaxBackend
from tests.test_max_import_options import _ExtendedFakeMaxRuntime
from tests.test_max_normals import _FakeName
from tw_formats import arm_format as armf
from tw_formats import rmv2_format as rf

REPO_ROOT = Path(__file__).resolve().parent.parent
BEECH_A_PATH = REPO_ROOT / "tests" / "Rome_2_Vegetation_Beech" / "beech_a.rigid_model_v2"
BEECH_B_PATH = REPO_ROOT / "tests" / "Rome_2_Vegetation_Beech" / "beech_b.rigid_model_v2"


def _quad_mesh(
    *,
    vertex_format: int = rf.VF_STATIC,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> rf.RmvMeshData:
    ox, oy, oz = offset
    pos = np.array(
        [
            [0.0 + ox, 0.0 + oy, 0.0 + oz],
            [1.0 + ox, 0.0 + oy, 0.0 + oz],
            [1.0 + ox, 1.0 + oy, 0.0 + oz],
            [0.0 + ox, 1.0 + oy, 0.0 + oz],
        ],
        dtype=np.float32,
    )
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint16)
    mesh = rf.RmvMeshData.empty(4, 2)
    mesh.raw_format = int(vertex_format)
    mesh.positions = pos
    mesh.uv0 = uv
    mesh.indices = indices
    if vertex_format != rf.VF_POSITION_UV:
        mesh.normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (4, 1))
        mesh.tangents = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (4, 1))
        mesh.binormals = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (4, 1))
    if vertex_format == rf.VF_WEIGHTED:
        mesh.bone_indices = np.zeros((4, 2), dtype=np.int32)
        mesh.bone_weights = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (4, 1))
    return mesh


def _rmv_model(
    *,
    name: str = "",
    material_id: int = rf.MAT_DEFAULT,
    vertex_format: int = rf.VF_STATIC,
    textures: list[tuple[int, str]] | None = None,
    alpha_mode: int = 0,
    render_flag: int = 0,
    shader_name: str = "weighted_standard_4",
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> rf.RmvModel:
    mesh = _quad_mesh(vertex_format=vertex_format, offset=offset)
    mat = rf.WeightedMaterial(
        material_id=material_id,
        vertex_format=vertex_format,
        model_name=name,
        textures=list(textures) if textures is not None else [],
        int_params=[(rf.INT_PARAM_ALPHA, alpha_mode)],
    )
    return rf.RmvModel(
        material=mat,
        mesh=mesh,
        render_flag=render_flag,
        shader_name=shader_name,
    )


def _arm_mesh(
    *,
    version: int = 3,
    diffuse: str = "wall_diffuse.dds",
    normal: str = "",
    texture_flags: list[int] | None = None,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> armf.ArmMesh:
    ox, oy, oz = offset
    pos = np.array(
        [
            [0.0 + ox, 0.0 + oy, 0.0 + oz],
            [1.0 + ox, 0.0 + oy, 0.0 + oz],
            [1.0 + ox, 1.0 + oy, 0.0 + oz],
            [0.0 + ox, 1.0 + oy, 0.0 + oz],
        ],
        dtype=np.float32,
    )
    norm = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (4, 1))
    uv0 = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    uv1 = uv0.copy()
    tan = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (4, 1))
    bn = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (4, 1))
    col = np.ones((4, 4), dtype=np.float32)
    idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    return armf.ArmMesh(
        version=version,
        textures=[diffuse, normal, "", ""],
        texture_flags=list(texture_flags) if texture_flags is not None else [0, 0, 0],
        float_params=[],
        vec4_params=[],
        bone_index=None,
        positions=pos,
        normals=norm,
        uv0=uv0,
        uv1=uv1,
        tangents=tan,
        binormals=bn,
        colours=col,
        indices=idx,
    )


def _write_arm(path: Path, meshes: list[armf.ArmMesh]) -> None:
    af = armf.ArmFile(meshes=meshes)
    af.bounding_box = af.computed_bounding_box()
    path.write_bytes(armf.save(af))


# ---------------------------------------------------------------------------
# 1. Tree LODs (real Beech_A + Attila patterns: reordered, subset, doubled)
# ---------------------------------------------------------------------------


def test_real_beech_tree_reduces_unique_materials_combined_and_helpers() -> None:
    if not BEECH_A_PATH.is_file():
        pytest.skip("beech_a.rigid_model_v2 fixture missing")

    # Combined mode: LOD0-LOD2 share ONE 2-slot Multi/Sub-Object; LOD3 gets 1 billboard material.
    b_comb = MockMaxBackend()
    _, stats_comb, warns_comb = import_rmv2.import_file(
        b_comb,
        str(BEECH_A_PATH),
        {
            "import_lods": "ALL",
            "create_helpers": False,
            "combine_lod_subobjects": True,
            "build_materials": True,
        },
    )
    assert not warns_comb
    nodes = stats_comb["nodes"]
    assert len(nodes) == 4
    assert nodes[0].material is nodes[1].material
    assert nodes[1].material is nodes[2].material
    assert nodes[0].material["material_type"] == "MULTI_SUB"
    assert nodes[0].material["numsubs"] == 2
    assert nodes[3].material is not nodes[0].material
    assert nodes[3].material["material_type"] == "PHYSICAL"
    # Total created materials: 2 sub-materials + 1 Multi/Sub-Object + 1 billboard = 4
    # (down from 3*3 + 1 = 10 previously!)
    multi_mats = [m for m in b_comb.created_materials if m["material_type"] == "MULTI_SUB"]
    single_mats = [m for m in b_comb.created_materials if m["material_type"] != "MULTI_SUB"]
    assert len(multi_mats) == 1
    assert len(single_mats) == 3  # bark, leaf, billboard

    # Non-combined helper mode: bark shared across LOD0-2, leaf shared across LOD0-2, billboard unique
    b_help = MockMaxBackend()
    _, stats_help, warns_help = import_rmv2.import_file(
        b_help,
        str(BEECH_A_PATH),
        {
            "import_lods": "ALL",
            "create_helpers": True,
            "build_materials": True,
        },
    )
    assert not warns_help
    assert len(b_help.created_materials) == 3
    help_nodes = stats_help["nodes"]
    assert len(help_nodes) == 7
    assert help_nodes[0].material is help_nodes[2].material
    assert help_nodes[0].material is help_nodes[4].material
    assert help_nodes[1].material is help_nodes[3].material
    assert help_nodes[1].material is help_nodes[5].material
    assert help_nodes[0].material is not help_nodes[1].material
    assert help_nodes[6].material not in (help_nodes[0].material, help_nodes[1].material)


def test_attila_tree_reordered_subset_and_doubled_lods_share_one_multisub(
    tmp_path: Path,
) -> None:
    bark_tex = [(0, "acacia_bark_diffuse.dds"), (1, "acacia_bark_normal.dds")]
    leaf_tex = [(0, "acacia_leaf_diffuse.dds"), (1, "acacia_leaf_normal.dds")]
    bb_tex = [(0, "acacia_billboard_diffuse.dds")]

    def _bark(dx: float = 0.0) -> rf.RmvModel:
        return _rmv_model(
            material_id=rf.MAT_TREE,
            vertex_format=rf.VF_VEGETATION,
            textures=bark_tex,
            offset=(dx, 0.0, 0.0),
        )

    def _leaf(dx: float = 0.0) -> rf.RmvModel:
        return _rmv_model(
            material_id=rf.MAT_TREE_LEAF,
            vertex_format=rf.VF_VEGETATION,
            textures=leaf_tex,
            offset=(dx, 1.0, 0.0),
        )

    bb = _rmv_model(
        material_id=rf.MAT_TREE_BILLBOARD,
        vertex_format=rf.VF_POSITION_UV,
        textures=bb_tex,
    )

    rmv = rf.RmvFile(
        version=6,
        skeleton_name="",
        lods=[
            # LOD0: duplicate sub-materials inside one LOD [bark, leaf, bark, leaf]
            rf.RmvLod(camera_distance=50.0, quality_level=0, models=[_bark(0), _leaf(0), _bark(2), _leaf(2)]),
            # LOD1: reordered [leaf, bark]
            rf.RmvLod(camera_distance=100.0, quality_level=1, models=[_leaf(), _bark()]),
            # LOD2: subset [leaf] only
            rf.RmvLod(camera_distance=150.0, quality_level=2, models=[_leaf()]),
            # LOD3: billboard (different material_id=89, vertex_format=VF_POSITION_UV)
            rf.RmvLod(camera_distance=300.0, quality_level=3, models=[bb]),
        ],
    )
    src = tmp_path / "acacia_a.rigid_model_v2"
    src.write_bytes(rf.save(rmv))

    backend = MockMaxBackend()
    _, stats, warns = import_rmv2.import_file(
        backend,
        str(src),
        {
            "import_lods": "ALL",
            "create_helpers": False,
            "combine_lod_subobjects": True,
            "build_materials": True,
        },
    )
    assert not warns
    n0, n1, n2, n3 = stats["nodes"]

    # LOD0, LOD1, LOD2 share ONE 2-slot Multi/Sub-Object material [1: bark, 2: leaf]
    assert n0.material is n1.material
    assert n1.material is n2.material
    assert n0.material["material_type"] == "MULTI_SUB"
    assert n0.material["name"] == "acacia_a"
    assert n0.material["numsubs"] == 2
    assert n0.material["material_ids"] == [1, 2]

    # Exact Material IDs on faces match the unified slots
    np.testing.assert_array_equal(n0.face_mat_ids, np.array([1, 1, 2, 2, 1, 1, 2, 2], dtype=np.int32))
    np.testing.assert_array_equal(n1.face_mat_ids, np.array([2, 2, 1, 1], dtype=np.int32))
    np.testing.assert_array_equal(n2.face_mat_ids, np.array([2, 2], dtype=np.int32))

    # Billboard LOD3 is completely distinct (standalone material, ID 1)
    assert n3.material is not n0.material
    assert n3.material["material_type"] == "PHYSICAL"
    np.testing.assert_array_equal(n3.face_mat_ids, np.array([1, 1], dtype=np.int32))

    assert len([m for m in backend.created_materials if m["material_type"] == "MULTI_SUB"]) == 1


# ---------------------------------------------------------------------------
# 2. Building destruct levels (multi-LOD RMV2 & multi-file NTW .rigid_model)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("combine_lods", [True, False])
def test_ntw_multifile_building_destruct_levels_share_within_destruct_only(
    tmp_path: Path, combine_lods: bool
) -> None:
    """LOD01/03/05 of destruct01 share ONE Multi/Sub-Object; destruct02 stays independent."""
    d1_l1 = tmp_path / "eu_church_piece01_destruct01_lod01.rigid_model"
    d1_l3 = tmp_path / "eu_church_piece01_destruct01_lod03.rigid_model"
    d1_l5 = tmp_path / "eu_church_piece01_destruct01_lod05.rigid_model"
    d2_l1 = tmp_path / "eu_church_piece01_destruct02_lod01.rigid_model"
    d2_l3 = tmp_path / "eu_church_piece01_destruct02_lod03.rigid_model"

    # destruct01: LOD1 [wall1, roof, rubble], LOD3 [wall1, roof, wall2] (overlapping + 1 extra), LOD5 [rubble]
    _write_arm(
        d1_l1,
        [
            _arm_mesh(version=3, diffuse="wall1.dds", offset=(0, 0, 0)),
            _arm_mesh(version=3, diffuse="roof.dds", offset=(1, 0, 0)),
            _arm_mesh(version=3, diffuse="rubble.dds", offset=(2, 0, 0)),
        ],
    )
    _write_arm(
        d1_l3,
        [
            _arm_mesh(version=3, diffuse="wall1.dds", offset=(0, 0, 0)),
            _arm_mesh(version=3, diffuse="roof.dds", offset=(1, 0, 0)),
            _arm_mesh(version=3, diffuse="wall2.dds", offset=(2, 0, 0)),
        ],
    )
    _write_arm(
        d1_l5,
        [
            _arm_mesh(version=3, diffuse="rubble.dds", offset=(0, 0, 0)),
            _arm_mesh(version=3, diffuse="wall1.dds", offset=(1, 0, 0)),
        ],
    )

    # destruct02: happens to use wall1 & roof too, MUST stay scoped to destruct02
    _write_arm(
        d2_l1,
        [
            _arm_mesh(version=3, diffuse="wall1.dds", offset=(0, 0, 0)),
            _arm_mesh(version=3, diffuse="roof.dds", offset=(1, 0, 0)),
        ],
    )
    _write_arm(
        d2_l3,
        [
            _arm_mesh(version=3, diffuse="roof.dds", offset=(0, 0, 0)),
            _arm_mesh(version=3, diffuse="wall1.dds", offset=(1, 0, 0)),
        ],
    )

    backend = MockMaxBackend()
    _, stats, warns = import_arm.import_files(
        backend,
        [str(d1_l1), str(d1_l3), str(d1_l5), str(d2_l1), str(d2_l3)],
        {
            "create_helpers": False,
            "combine_lod_subobjects": combine_lods,
            "build_materials": True,
        },
    )
    assert not warns
    nodes = stats["nodes"]

    if combine_lods:
        n_d1_1, n_d1_3, n_d1_5, n_d2_1, n_d2_3 = nodes
        # All 3 LODs of destruct01 share ONE 4-slot Multi/Sub-Object [wall1, roof, rubble, wall2]
        assert n_d1_1.material is n_d1_3.material
        assert n_d1_1.material is n_d1_5.material
        assert n_d1_1.material["material_type"] == "MULTI_SUB"
        assert n_d1_1.material["name"] == "eu_church_piece01_destruct01"
        assert n_d1_1.material["numsubs"] == 4
        np.testing.assert_array_equal(n_d1_1.face_mat_ids, np.array([1, 1, 2, 2, 3, 3], dtype=np.int32))
        np.testing.assert_array_equal(n_d1_3.face_mat_ids, np.array([1, 1, 2, 2, 4, 4], dtype=np.int32))
        np.testing.assert_array_equal(n_d1_5.face_mat_ids, np.array([3, 3, 1, 1], dtype=np.int32))

        # Both LODs of destruct02 share THEIR OWN 2-slot Multi/Sub-Object [wall1, roof]
        assert n_d2_1.material is n_d2_3.material
        assert n_d2_1.material is not n_d1_1.material
        assert n_d2_1.material["name"] == "eu_church_piece01_destruct02"
        assert n_d2_1.material["numsubs"] == 2
        np.testing.assert_array_equal(n_d2_1.face_mat_ids, np.array([1, 1, 2, 2], dtype=np.int32))
        np.testing.assert_array_equal(n_d2_3.face_mat_ids, np.array([2, 2, 1, 1], dtype=np.int32))
    else:
        # 3 + 3 + 2 = 8 nodes for destruct01; 2 + 2 = 4 nodes for destruct02
        d1_nodes = nodes[:8]
        d2_nodes = nodes[8:]
        d1_mat = d1_nodes[0].material
        d2_mat = d2_nodes[0].material
        assert d1_mat["material_type"] == "MULTI_SUB" and d1_mat["numsubs"] == 4
        assert d2_mat["material_type"] == "MULTI_SUB" and d2_mat["numsubs"] == 2
        assert d1_mat is not d2_mat
        assert all(n.material is d1_mat for n in d1_nodes)
        assert all(n.material is d2_mat for n in d2_nodes)
        # Verify remapped Material IDs on destruct01 LOD3 wall2 (slot 4) and LOD5 rubble/wall1 (slots 3, 1)
        np.testing.assert_array_equal(d1_nodes[5].face_mat_ids, np.array([4, 4], dtype=np.int32))
        np.testing.assert_array_equal(d1_nodes[6].face_mat_ids, np.array([3, 3], dtype=np.int32))
        np.testing.assert_array_equal(d1_nodes[7].face_mat_ids, np.array([1, 1], dtype=np.int32))


# ---------------------------------------------------------------------------
# 3. Zero assumptions: unique materials MUST still be created whenever types differ
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reason", "lod0_kwargs", "lod1_kwargs"),
    [
        (
            "different_vertex_format",
            {"material_id": rf.MAT_DEFAULT, "vertex_format": rf.VF_STATIC, "textures": [(0, "wall.dds")]},
            {"material_id": rf.MAT_DEFAULT, "vertex_format": rf.VF_WEIGHTED, "textures": [(0, "wall.dds")]},
        ),
        (
            "different_material_id",
            {"material_id": rf.MAT_DEFAULT, "vertex_format": rf.VF_STATIC, "textures": [(0, "wall.dds")]},
            {"material_id": rf.MAT_TREE, "vertex_format": rf.VF_STATIC, "textures": [(0, "wall.dds")]},
        ),
        (
            "different_alpha_mode",
            {"material_id": rf.MAT_DEFAULT, "vertex_format": rf.VF_STATIC, "textures": [(0, "wall.dds")], "alpha_mode": 0},
            {"material_id": rf.MAT_DEFAULT, "vertex_format": rf.VF_STATIC, "textures": [(0, "wall.dds")], "alpha_mode": 1},
        ),
        (
            "different_render_flag",
            {"material_id": rf.MAT_DEFAULT, "vertex_format": rf.VF_STATIC, "textures": [(0, "wall.dds")], "render_flag": 0},
            {"material_id": rf.MAT_DEFAULT, "vertex_format": rf.VF_STATIC, "textures": [(0, "wall.dds")], "render_flag": 1},
        ),
        (
            "different_shader_name",
            {"material_id": rf.MAT_DEFAULT, "vertex_format": rf.VF_STATIC, "textures": [(0, "wall.dds")], "shader_name": "default_shader"},
            {"material_id": rf.MAT_DEFAULT, "vertex_format": rf.VF_STATIC, "textures": [(0, "wall.dds")], "shader_name": "rigid_alpha"},
        ),
        (
            "different_diffuse_texture",
            {"material_id": rf.MAT_DEFAULT, "vertex_format": rf.VF_STATIC, "textures": [(0, "wall_lod0.dds")]},
            {"material_id": rf.MAT_DEFAULT, "vertex_format": rf.VF_STATIC, "textures": [(0, "wall_lod1_atlas.dds")]},
        ),
        (
            "different_normal_texture",
            {"material_id": rf.MAT_DEFAULT, "vertex_format": rf.VF_STATIC, "textures": [(0, "wall.dds"), (1, "wall_n_a.dds")]},
            {"material_id": rf.MAT_DEFAULT, "vertex_format": rf.VF_STATIC, "textures": [(0, "wall.dds"), (1, "wall_n_b.dds")]},
        ),
        (
            "different_mask_texture",
            {"material_id": rf.MAT_DEFAULT, "vertex_format": rf.VF_STATIC, "textures": [(0, "wall.dds"), (3, "mask_a.dds")]},
            {"material_id": rf.MAT_DEFAULT, "vertex_format": rf.VF_STATIC, "textures": [(0, "wall.dds"), (3, "mask_b.dds")]},
        ),
    ],
)
def test_rmv2_never_assumes_sharing_when_any_material_or_vertex_property_differs(
    tmp_path: Path,
    reason: str,
    lod0_kwargs: dict,
    lod1_kwargs: dict,
) -> None:
    rmv = rf.RmvFile(
        version=6,
        skeleton_name="",
        lods=[
            rf.RmvLod(camera_distance=50.0, quality_level=0, models=[_rmv_model(**lod0_kwargs)]),
            rf.RmvLod(camera_distance=150.0, quality_level=1, models=[_rmv_model(**lod1_kwargs)]),
        ],
    )
    src = tmp_path / f"check_{reason}.rigid_model_v2"
    src.write_bytes(rf.save(rmv))

    backend = MockMaxBackend()
    _, stats, warns = import_rmv2.import_file(
        backend,
        str(src),
        {
            "import_lods": "ALL",
            "create_helpers": False,
            "combine_lod_subobjects": True,
            "build_materials": True,
        },
    )
    assert not warns
    n0, n1 = stats["nodes"]
    assert n0.material is not None and n1.material is not None
    assert n0.material is not n1.material, f"Falsely shared material on {reason}"


def test_arm_never_assumes_sharing_when_arm_version_or_texture_flags_differ(
    tmp_path: Path,
) -> None:
    # Different ARM version (v3 vs v5, matching real NTW edge case!) -> MUST remain unique
    f_v3 = tmp_path / "fort_piece01_destruct01_lod01.rigid_model"
    f_v5 = tmp_path / "fort_piece01_destruct01_lod03.rigid_model"
    _write_arm(f_v3, [_arm_mesh(version=3, diffuse="stone.dds"), _arm_mesh(version=3, diffuse="wood.dds")])
    _write_arm(f_v5, [_arm_mesh(version=5, diffuse="stone.dds"), _arm_mesh(version=5, diffuse="wood.dds")])

    b1 = MockMaxBackend()
    _, s1, w1 = import_arm.import_files(
        b1,
        [str(f_v3), str(f_v5)],
        {"create_helpers": False, "combine_lod_subobjects": True, "build_materials": True},
    )
    assert not w1
    assert s1["nodes"][0].material is not s1["nodes"][1].material

    # Different texture flags on same version & textures -> MUST remain unique
    f_tf0 = tmp_path / "gate_piece01_destruct01_lod01.rigid_model"
    f_tf1 = tmp_path / "gate_piece01_destruct01_lod03.rigid_model"
    _write_arm(f_tf0, [_arm_mesh(version=3, diffuse="stone.dds", texture_flags=[0, 0, 0])])
    _write_arm(f_tf1, [_arm_mesh(version=3, diffuse="stone.dds", texture_flags=[1, 0, 0])])

    b2 = MockMaxBackend()
    _, s2, w2 = import_arm.import_files(
        b2,
        [str(f_tf0), str(f_tf1)],
        {"create_helpers": False, "combine_lod_subobjects": True, "build_materials": True},
    )
    assert not w2
    assert s2["nodes"][0].material is not s2["nodes"][1].material


def test_unrelated_rmv2_files_do_not_cross_share_materials(tmp_path: Path) -> None:
    if not (BEECH_A_PATH.is_file() and BEECH_B_PATH.is_file()):
        pytest.skip("Beech fixtures missing")
    backend = MockMaxBackend()
    _, stats, warns = import_rmv2.import_files(
        backend,
        [str(BEECH_A_PATH), str(BEECH_B_PATH)],
        {
            "import_lods": "ALL",
            "create_helpers": False,
            "combine_lod_subobjects": True,
            "build_materials": True,
        },
    )
    assert not warns
    nodes = stats["nodes"]
    assert len(nodes) == 8
    # Beech_A LOD0-2 share one Multi/Sub-Object; Beech_B LOD0-2 share their own separate one
    assert nodes[0].material is nodes[1].material is nodes[2].material
    assert nodes[4].material is nodes[5].material is nodes[6].material
    assert nodes[0].material is not nodes[4].material


# ---------------------------------------------------------------------------
# 4. LiveMaxBackend mock test verifying minimal Multimaterial allocations in 3ds Max
# ---------------------------------------------------------------------------


def test_live_backend_creates_single_multimaterial_across_shared_tree_lods(
    monkeypatch, tmp_path: Path
) -> None:
    class _CountingMaxRuntime(_ExtendedFakeMaxRuntime):
        def __init__(self) -> None:
            super().__init__(renderer_name="Default_Scanline_Renderer")
            self.units = SimpleNamespace(
                SystemType=_FakeName("meters"), SystemScale=1.0
            )
            self._app_data: dict[tuple[int, int], str] = {}
            self.multimaterial_calls = 0
            self.standard_calls = 0

        def getAppData(self, node, slot: int) -> str | None:
            return self._app_data.get((int(node.inode.handle), int(slot)))

        def setAppData(self, node, slot: int, value: str) -> None:
            self._app_data[(int(node.inode.handle), int(slot))] = str(value)

        def Multimaterial(self, numsubs: int = 1, name: str = ""):
            self.multimaterial_calls += 1
            return super().Multimaterial(numsubs=numsubs, name=name)

        def Standardmaterial(self, name: str = ""):
            self.standard_calls += 1
            return super().Standardmaterial(name=name)

    rt = _CountingMaxRuntime()
    for layer_obj in rt._layers.values():
        layer_obj.addNode = lambda _n: None  # type: ignore[attr-defined]
    fake_pymxs = types.ModuleType("pymxs")
    fake_pymxs.runtime = rt  # type: ignore[attr-defined]
    fake_pymxs.undo = lambda *_a, **_kw: contextlib.nullcontext()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pymxs", fake_pymxs)
    backend = LiveMaxBackend()

    bark = _rmv_model(
        material_id=rf.MAT_TREE,
        vertex_format=rf.VF_VEGETATION,
        textures=[(0, "pine_bark_diffuse.dds")],
    )
    leaf = _rmv_model(
        material_id=rf.MAT_TREE_LEAF,
        vertex_format=rf.VF_VEGETATION,
        textures=[(0, "pine_leaf_diffuse.dds")],
    )
    bb = _rmv_model(
        material_id=rf.MAT_TREE_BILLBOARD,
        vertex_format=rf.VF_POSITION_UV,
        textures=[(0, "pine_bb_diffuse.dds")],
    )
    rmv = rf.RmvFile(
        version=6,
        skeleton_name="",
        lods=[
            rf.RmvLod(camera_distance=50.0, quality_level=0, models=[bark, leaf]),
            rf.RmvLod(camera_distance=100.0, quality_level=1, models=[bark, leaf]),
            rf.RmvLod(camera_distance=150.0, quality_level=2, models=[leaf, bark]),
            rf.RmvLod(camera_distance=300.0, quality_level=3, models=[bb]),
        ],
    )
    src = tmp_path / "pine_a.rigid_model_v2"
    src.write_bytes(rf.save(rmv))

    _, stats, warns = import_rmv2.import_file(
        backend,
        str(src),
        {
            "import_lods": "ALL",
            "create_helpers": False,
            "combine_lod_subobjects": True,
            "build_materials": True,
        },
    )
    assert not warns
    n0, n1, n2, n3 = stats["nodes"]
    assert rt.multimaterial_calls == 1
    assert rt.standard_calls == 3  # bark, leaf, billboard (was 7 before!)
    assert n0.material is n1.material is n2.material
    assert n0.material.name == "pine_a"
    assert n0.material.numsubs == 2
    assert n3.material is not n0.material
    # LOD2 had [leaf, bark] -> faces 1-2 got ID 2 (leaf), faces 3-4 got ID 1 (bark)
    assert [n2.face_mat_ids[f] for f in (1, 2, 3, 4)] == [2, 2, 1, 1]


def test_strip_lod_tokens_and_lod_family_helpers() -> None:
    assert materials.strip_lod_tokens("Beech_A_lod01_mat1") == "Beech_A_mat1"
    assert materials.strip_lod_tokens("eu_house_piece01a_destruct01_lod03") == "eu_house_piece01a_destruct01"
    assert materials.strip_lod_tokens("body_a") == "body_a"
    assert materials.lod_family_key("/tmp/eu_house_piece01_destruct01_lod01.rigid_model") == (
        "/tmp",
        "eu_house_piece01_destruct01",
    )
    assert materials.lod_family_key("/tmp/Beech_A.rigid_model_v2") is None
    assert materials.lod_family_base_name("/tmp/eu_house_piece01_destruct01_lod05.rigid_model") == (
        "eu_house_piece01_destruct01"
    )
