"""Comprehensive tests for legacy multi-file import, building piece letter naming, combined LODs, and Multi/Sub-Object materials."""

from __future__ import annotations

import contextlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets

from max_rmv2 import (
    import_anim,
    import_arm,
    import_rma,
    import_rmv2,
    import_vmpf,
    import_vwm,
    scene_layout,
    skeleton,
    startup,
)
from max_rmv2.max_backend import LiveMaxBackend
from max_rmv2.ui.dialogs import (
    ImportArmDialog,
    ImportRmaDialog,
    ImportVmpfDialog,
    ImportVwmDialog,
)
from max_rmv2.ui.main_panel import TotalWarDockWidget
from tests.mock_max_backend import MockMaxBackend
from tests.test_max_import_options import _ExtendedFakeMaxRuntime
from tests.test_max_normals import _FakeName
from tw_formats import anim_format as af
from tw_formats import arm_format as armf
from tw_formats import rmv2_format as rf
from tw_formats import vmpf_format as vf
from tw_formats import vwm_format as vwmf


def _quad_geometry_game(
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, ...]:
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
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    return pos, norm, uv0, uv1, tan, bn, col, indices


def _make_legacy_anim(version: int = 1, frames: int = 3) -> af.AnimFile:
    bones = [
        af.AnimBone(name="root", parent=-1),
        af.AnimBone(name="upper", parent=0),
    ]
    trans = np.zeros((frames, 2, 3), dtype=np.float32)
    rots = np.zeros((frames, 2, 4), dtype=np.float32)
    rots[:, :, 3] = 1.0
    for f in range(frames):
        trans[f, 0] = [0.0, 0.25 + 0.05 * f, 0.0]
        trans[f, 1] = [0.5, 0.8, 0.0]
    return af.build_simple(
        version=version,
        skeleton_name="",
        frame_rate=20.0,
        bones=bones,
        translations=trans,
        rotations=rots,
    )


def _make_arm_mesh(
    *,
    version: int = 5,
    bone_index: int | None = None,
    diffuse: str = "tex_diffuse.dds",
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> armf.ArmMesh:
    pos, norm, uv0, uv1, tan, bn, col, indices = _quad_geometry_game(offset)
    floats, vec4s = armf.default_params() if version >= 4 else ([], [])
    return armf.ArmMesh(
        version=version,
        textures=[diffuse, "", "", ""],
        texture_flags=[0, 0, 0],
        float_params=floats,
        vec4_params=vec4s,
        bone_index=bone_index,
        positions=pos,
        normals=norm,
        uv0=uv0,
        uv1=uv1,
        tangents=tan,
        binormals=bn,
        colours=col,
        indices=indices,
    )


def _make_rmv2_model(
    model_name: str,
    diffuse: str,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> rf.RmvModel:
    pos, norm, uv0, uv1, tan, bn, col, indices = _quad_geometry_game(offset)
    mesh = rf.RmvMeshData.empty(len(pos), len(indices) // 3)
    mesh.positions = pos
    mesh.normals = norm
    mesh.uv0 = uv0
    mesh.uv1 = uv1
    mesh.tangents = tan
    mesh.binormals = bn
    mesh.colours = col
    mesh.indices = indices.astype(np.uint16)

    mat = rf.WeightedMaterial(
        material_id=rf.MAT_DEFAULT,
        vertex_format=rf.VF_STATIC,
        model_name=model_name,
        textures=[(rf.TEXTURE_TYPE_DIFFUSE, diffuse)],
    )
    return rf.RmvModel(
        material=mat,
        mesh=mesh,
        render_flag=0,
        shader_name="weighted_standard_4",
    )


def _assert_all_interactive_widgets_have_tooltips(dialog: QtWidgets.QDialog) -> None:
    widget_types = (
        QtWidgets.QCheckBox,
        QtWidgets.QComboBox,
        QtWidgets.QDoubleSpinBox,
        QtWidgets.QSpinBox,
        QtWidgets.QLineEdit,
        QtWidgets.QPushButton,
    )
    for w in dialog.findChildren(QtWidgets.QWidget):
        if isinstance(w, widget_types) and not w.isHidden():
            if w.objectName() == "qt_spinbox_lineedit":
                continue
            assert w.toolTip().strip(), f"Widget {w!r} ({w.objectName()}) lacks a tooltip"


# ---------------------------------------------------------------------------
# 1. Unit tests for building piece letter naming & combined_lod_name
# ---------------------------------------------------------------------------


def test_plan_building_piece_lod_and_combined_name_edge_cases() -> None:
    # Literal _piece01_destruct01_lod01_0/_1/_2 inputs
    plans = scene_layout.plan_building_piece_lod(
        [
            "_piece01_destruct01_lod01_0",
            "_piece01_destruct01_lod01_1",
            "_piece01_destruct01_lod01_2",
        ],
        "building",
        lod_index=0,
        lod_count=1,
    )
    assert [p["name"] for p in plans if p is not None] == [
        "_piece01a_destruct01_lod01",
        "_piece01b_destruct01_lod01",
        "_piece01c_destruct01_lod01",
    ]
    assert [p["mat_id"] for p in plans if p is not None] == [1, 2, 3]
    assert all(p["group_size"] == 3 for p in plans if p is not None)

    # RMv1 stem with empty submesh names
    rmv1_plans = scene_layout.plan_building_piece_lod(
        ["", "", ""],
        "eu_house_piece01_destruct01_lod01",
        lod_index=0,
        lod_count=1,
    )
    assert [p["name"] for p in rmv1_plans if p is not None] == [
        "eu_house_piece01a_destruct01_lod01",
        "eu_house_piece01b_destruct01_lod01",
        "eu_house_piece01c_destruct01_lod01",
    ]
    assert [p["mat_id"] for p in rmv1_plans if p is not None] == [1, 2, 3]

    # >26 subobjects bijective letters
    assert scene_layout.index_to_piece_letter(0) == "a"
    assert scene_layout.index_to_piece_letter(25) == "z"
    assert scene_layout.index_to_piece_letter(26) == "aa"
    many_plans = scene_layout.plan_building_piece_lod(
        [""] * 27,
        "palace_piece01_destruct01_lod01",
        lod_index=0,
        lod_count=1,
    )
    assert many_plans[0] is not None and many_plans[0]["name"] == "palace_piece01a_destruct01_lod01"
    assert many_plans[25] is not None and many_plans[25]["name"] == "palace_piece01z_destruct01_lod01"
    assert many_plans[26] is not None and many_plans[26]["name"] == "palace_piece01aa_destruct01_lod01"
    assert many_plans[26]["mat_id"] == 27

    # Multiple distinct piece groups in the same LOD keep independent letters & MatIDs
    multi_group = scene_layout.plan_building_piece_lod(
        [
            "fort_piece01_destruct01_lod01_0",
            "fort_piece01_destruct01_lod01_1",
            "fort_piece02_destruct01_lod01_0",
            "fort_piece02_destruct01_lod01_1",
        ],
        "fort",
        lod_index=0,
        lod_count=1,
    )
    assert [p["name"] for p in multi_group if p is not None] == [
        "fort_piece01a_destruct01_lod01",
        "fort_piece01b_destruct01_lod01",
        "fort_piece02a_destruct01_lod01",
        "fort_piece02b_destruct01_lod01",
    ]
    assert [p["mat_id"] for p in multi_group if p is not None] == [1, 2, 1, 2]
    assert multi_group[0]["group_key"] != multi_group[2]["group_key"]

    # Multi-LOD building appends _lod01 / _lod02 once without duplication
    lod0 = scene_layout.plan_building_piece_lod(
        ["castle_piece01_destruct01_0", "castle_piece01_destruct01_1"],
        "castle_piece01_destruct01",
        lod_index=0,
        lod_count=2,
    )
    lod1 = scene_layout.plan_building_piece_lod(
        ["castle_piece01_destruct01_0", "castle_piece01_destruct01_1"],
        "castle_piece01_destruct01",
        lod_index=1,
        lod_count=2,
    )
    assert [p["name"] for p in lod0 if p is not None] == [
        "castle_piece01a_destruct01_lod01",
        "castle_piece01b_destruct01_lod01",
    ]
    assert [p["name"] for p in lod1 if p is not None] == [
        "castle_piece01a_destruct01_lod02",
        "castle_piece01b_destruct01_lod02",
    ]

    # Already-lettered inputs keep distinct letters
    lettered = scene_layout.plan_building_piece_lod(
        ["wall_piece01a_destruct01_lod01", "wall_piece01b_destruct01_lod01"],
        "wall",
        lod_index=0,
        lod_count=1,
    )
    assert [p["name"] for p in lettered if p is not None] == [
        "wall_piece01a_destruct01_lod01",
        "wall_piece01b_destruct01_lod01",
    ]
    assert [p["mat_id"] for p in lettered if p is not None] == [1, 2]

    # Single mesh in group gets no extra letter
    single = scene_layout.plan_building_piece_lod(
        ["hut_piece01_destruct01_lod01"],
        "hut_piece01_destruct01_lod01",
        lod_index=0,
        lod_count=1,
    )
    assert single[0] is not None
    assert single[0]["name"] == "hut_piece01_destruct01_lod01"
    assert single[0]["group_size"] == 1

    # False-positive guard
    assert scene_layout.parse_building_piece_name("masterpiece01_destruct01") is None
    assert scene_layout.plan_building_piece_lod(
        ["masterpiece01_destruct01"], "masterpiece01_destruct01"
    ) == [None]

    # Multi-word destruction tag
    rubble = scene_layout.plan_building_piece_lod(
        [
            "eu_house_piece01_destruct01_rubble_burn_lod01_0",
            "eu_house_piece01_destruct01_rubble_burn_lod01_1",
        ],
        "eu_house",
    )
    assert [p["name"] for p in rubble if p is not None] == [
        "eu_house_piece01a_destruct01_rubble_burn_lod01",
        "eu_house_piece01b_destruct01_rubble_burn_lod01",
    ]

    # combined_lod_name avoids _lod01_lod01
    assert (
        scene_layout.combined_lod_name("eu_house_piece01_destruct01_lod01", 0, 1)
        == "eu_house_piece01_destruct01_lod01"
    )
    assert scene_layout.combined_lod_name("cannon", 0, 1) == "cannon_lod01"
    assert scene_layout.combined_lod_name("cannon", 1, 3) == "cannon_lod02"


# ---------------------------------------------------------------------------
# 2. Separate building pieces with ascending MatIDs & shared Multi/Sub-Object
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("create_helpers", [True, False])
@pytest.mark.parametrize("import_as_poly", [False, True])
@pytest.mark.parametrize(
    ("renderer_name", "expected_sub_mat"),
    [
        ("Default_Scanline_Renderer", "STANDARD"),
        ("Arnold", "PHYSICAL"),
    ],
)
def test_rmv1_separate_building_pieces_letters_mat_ids_and_shared_multisub(
    tmp_path: Path,
    create_helpers: bool,
    import_as_poly: bool,
    renderer_name: str,
    expected_sub_mat: str,
) -> None:
    meshes = [
        _make_arm_mesh(version=3, diffuse=f"wall_{i}.dds", offset=(float(i) * 2.0, 0.0, 0.0))
        for i in range(3)
    ]
    arm_in = armf.ArmFile(
        meshes=meshes,
        bounding_box=armf.ArmFile(meshes=meshes).computed_bounding_box(),
    )
    src = tmp_path / "eu_house_piece01_destruct01_lod01.rigid_model"
    src.write_bytes(armf.save(arm_in))

    backend = MockMaxBackend(
        system_unit_type="inches",
        system_unit_scale=1.0,
        renderer_name=renderer_name,
    )
    root, stats, warnings = import_arm.import_file(
        backend,
        str(src),
        {
            "create_helpers": create_helpers,
            "combine_lod_subobjects": False,
            "build_materials": True,
            "import_as_editable_poly": import_as_poly,
        },
    )
    assert not warnings
    assert (root is not None) is create_helpers
    assert stats["meshes"] == 3

    nodes = stats["nodes"]
    assert [n.name for n in nodes] == [
        "eu_house_piece01a_destruct01_lod01",
        "eu_house_piece01b_destruct01_lod01",
        "eu_house_piece01c_destruct01_lod01",
    ]
    expected_mesh_type = "EDITABLE_POLY" if import_as_poly else "EDITABLE_MESH"
    assert all(n.mesh_type == expected_mesh_type for n in nodes)

    shared_mat = nodes[0].material
    assert shared_mat is not None
    assert shared_mat["material_type"] == "MULTI_SUB"
    assert shared_mat["numsubs"] == 3
    assert shared_mat["material_ids"] == [1, 2, 3]
    assert shared_mat["sub_names"] == [n.name for n in nodes]
    assert [sm["material_type"] for sm in shared_mat["sub_materials"]] == [expected_sub_mat] * 3

    for expected_id, node in enumerate(nodes, start=1):
        assert node.material is shared_mat
        assert node.face_mat_ids is not None
        np.testing.assert_array_equal(
            node.face_mat_ids, np.full((2,), expected_id, dtype=np.int32)
        )


def test_rmv2_separate_building_pieces_across_multiple_lods(tmp_path: Path) -> None:
    lod0_models = [
        _make_rmv2_model(f"_piece01_destruct01_lod01_{i}", f"lod0_diff_{i}.dds", (float(i), 0.0, 0.0))
        for i in range(3)
    ]
    lod1_models = [
        _make_rmv2_model(f"_piece01_destruct01_lod02_{i}", f"lod1_diff_{i}.dds", (float(i), 1.0, 0.0))
        for i in range(2)
    ]
    rmv = rf.RmvFile(
        version=6,
        skeleton_name="",
        lods=[
            rf.RmvLod(camera_distance=100.0, quality_level=0, models=lod0_models),
            rf.RmvLod(camera_distance=200.0, quality_level=1, models=lod1_models),
        ],
    )
    src = tmp_path / "empire_fort_piece01_destruct01.rigid_model_v2"
    src.write_bytes(rf.save(rmv))

    backend = MockMaxBackend()
    root, stats, warnings = import_rmv2.import_file(
        backend,
        str(src),
        {
            "create_helpers": True,
            "combine_lod_subobjects": False,
            "build_materials": True,
        },
    )
    assert root is not None
    assert not warnings
    assert stats["lods"] == 2
    assert stats["meshes"] == 5

    lod0_nodes = stats["nodes"][:3]
    lod1_nodes = stats["nodes"][3:]
    assert [n.name for n in lod0_nodes] == [
        "_piece01a_destruct01_lod01",
        "_piece01b_destruct01_lod01",
        "_piece01c_destruct01_lod01",
    ]
    assert [n.name for n in lod1_nodes] == [
        "_piece01a_destruct01_lod02",
        "_piece01b_destruct01_lod02",
    ]

    lod0_mat = lod0_nodes[0].material
    lod1_mat = lod1_nodes[0].material
    assert lod0_mat is not None and lod1_mat is not None
    assert lod0_mat is not lod1_mat
    assert lod0_mat["material_type"] == "MULTI_SUB" and lod0_mat["numsubs"] == 3
    assert lod1_mat["material_type"] == "MULTI_SUB" and lod1_mat["numsubs"] == 2
    for idx, n in enumerate(lod0_nodes, start=1):
        assert n.material is lod0_mat
        np.testing.assert_array_equal(n.face_mat_ids, np.full((2,), idx, dtype=np.int32))
    for idx, n in enumerate(lod1_nodes, start=1):
        assert n.material is lod1_mat
        np.testing.assert_array_equal(n.face_mat_ids, np.full((2,), idx, dtype=np.int32))


def test_live_backend_rmv1_separate_building_pieces_mat_ids_and_poly(
    monkeypatch, tmp_path: Path
) -> None:
    class _BuildingFakeRuntime(_ExtendedFakeMaxRuntime):
        def __init__(self, *, renderer_name: str = "Arnold") -> None:
            super().__init__(renderer_name=renderer_name)
            self.units = SimpleNamespace(
                SystemType=_FakeName("meters"), SystemScale=1.0
            )
            self._app_data: dict[tuple[int, int], str] = {}

        def getAppData(self, node, slot: int) -> str | None:
            return self._app_data.get((int(node.inode.handle), int(slot)))

        def setAppData(self, node, slot: int, value: str) -> None:
            self._app_data[(int(node.inode.handle), int(slot))] = str(value)

    rt = _BuildingFakeRuntime(renderer_name="Default_Scanline_Renderer")
    for layer_obj in rt._layers.values():
        layer_obj.addNode = lambda _n: None  # type: ignore[attr-defined]
    fake_pymxs = types.ModuleType("pymxs")
    fake_pymxs.runtime = rt  # type: ignore[attr-defined]
    fake_pymxs.undo = lambda *_a, **_kw: contextlib.nullcontext()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pymxs", fake_pymxs)
    backend = LiveMaxBackend()

    meshes = [
        _make_arm_mesh(version=3, diffuse=f"brick_{i}.dds", offset=(float(i), 0.0, 0.0))
        for i in range(3)
    ]
    arm_in = armf.ArmFile(
        meshes=meshes,
        bounding_box=armf.ArmFile(meshes=meshes).computed_bounding_box(),
    )
    src = tmp_path / "eu_house_piece01_destruct01_lod01.rigid_model"
    src.write_bytes(armf.save(arm_in))

    root, stats, warnings = import_arm.import_file(
        backend,
        str(src),
        {
            "create_helpers": False,
            "combine_lod_subobjects": False,
            "build_materials": True,
            "import_as_editable_poly": True,
        },
    )
    assert root is None
    assert not warnings
    assert rt.convert_poly_calls == 3

    nodes = stats["nodes"]
    assert [n.name for n in nodes] == [
        "eu_house_piece01a_destruct01_lod01",
        "eu_house_piece01b_destruct01_lod01",
        "eu_house_piece01c_destruct01_lod01",
    ]
    shared_mat = nodes[0].material
    assert shared_mat.class_name == "Multimaterial"
    assert shared_mat.numsubs == 3
    assert shared_mat.materialIDList == [1, 2, 3]
    for expected_id, node in enumerate(nodes, start=1):
        assert node.is_poly is True
        assert node.material is shared_mat
        assert [node.face_mat_ids[f] for f in (1, 2)] == [expected_id, expected_id]


# ---------------------------------------------------------------------------
# 3. Combine LOD subobjects across legacy formats (ARM/Rigid, VWM, RMA, VMPF)
# ---------------------------------------------------------------------------


def test_arm_combine_lod_subobjects_with_multi_bone_baking(tmp_path: Path) -> None:
    backend = MockMaxBackend(system_unit_type="meters", system_unit_scale=1.0)
    anim_path = tmp_path / "skel.anim"
    anim_path.write_bytes(af.save(_make_legacy_anim(version=1, frames=2)))
    skel_root, _, _ = import_anim.import_file(backend, str(anim_path))
    bone0 = skeleton.bone_nodes_by_index(backend, skel_root)[0]
    bone1 = skeleton.bone_nodes_by_index(backend, skel_root)[1]
    bone0_t = backend.get_node_transform_mat4(bone0)[:3, 3]
    bone1_t = backend.get_node_transform_mat4(bone1)[:3, 3]

    m0 = _make_arm_mesh(version=5, bone_index=0, diffuse="part0.dds")
    m1 = _make_arm_mesh(version=5, bone_index=1, diffuse="part1.dds")
    arm_in = armf.ArmFile(meshes=[m0, m1])
    src = tmp_path / "turret.animatable_rigid_model"
    src.write_bytes(armf.save(arm_in))

    backend.set_selection([skel_root])
    root, stats, warnings = import_arm.import_file(
        backend,
        str(src),
        {
            "create_helpers": False,
            "combine_lod_subobjects": True,
            "build_materials": True,
            "import_as_editable_poly": True,
        },
    )
    assert root is None
    assert not warnings
    assert stats["meshes"] == 1
    node = stats["nodes"][0]
    assert node.name == "turret_lod01"
    assert node.mesh_type == "EDITABLE_POLY"
    assert len(node.tris) == 4
    np.testing.assert_array_equal(node.face_mat_ids, np.array([1, 1, 2, 2], dtype=np.int32))
    assert node.material is not None and node.material["material_type"] == "MULTI_SUB"
    assert node.material["numsubs"] == 2
    # Check world-space bone transform was baked into each part's vertices
    np.testing.assert_allclose(node.positions[0], bone0_t, atol=1e-4)
    np.testing.assert_allclose(node.positions[4], bone1_t, atol=1e-4)

    # RMv1 building already ending with _lod01 does not duplicate _lod01
    building_src = tmp_path / "eu_house_piece01_destruct01_lod01.rigid_model"
    building_arm = armf.ArmFile(
        meshes=[
            _make_arm_mesh(version=3, diffuse="a.dds"),
            _make_arm_mesh(version=3, diffuse="b.dds", offset=(2.0, 0.0, 0.0)),
        ],
        bounding_box=(-1.0, -1.0, -1.0, 3.0, 2.0, 1.0),
    )
    building_src.write_bytes(armf.save(building_arm))
    b_backend = MockMaxBackend()
    _, b_stats, _ = import_arm.import_file(
        b_backend,
        str(building_src),
        {
            "create_helpers": False,
            "combine_lod_subobjects": True,
            "build_materials": True,
        },
    )
    b_node = b_stats["nodes"][0]
    assert b_node.name == "eu_house_piece01_destruct01_lod01"
    assert b_node.material["material_type"] == "MULTI_SUB"
    np.testing.assert_array_equal(b_node.face_mat_ids, np.array([1, 1, 2, 2], dtype=np.int32))


def test_vwm_combine_lod_subobjects_with_skinned_and_attachments(tmp_path: Path) -> None:
    backend = MockMaxBackend(system_unit_type="meters", system_unit_scale=1.0)
    bones = [af.AnimBone(name="b0", parent=-1), af.AnimBone(name="b1", parent=0)]
    t = np.array([[[0, 0, 0], [0, 1, 0]]], dtype=np.float32)
    r = np.tile(np.array([[[0, 0, 0, 1]]], dtype=np.float32), (1, 2, 1))
    skel_path = tmp_path / "unit.anim"
    skel_path.write_bytes(af.save(af.build_simple(1, "", 20.0, bones, t, r)))
    skel_root, _, _ = import_anim.import_file(backend, str(skel_path))

    pos, norm, uv0, _uv1, tan, bn, _col, indices = _quad_geometry_game()
    packed = vwmf.build_influences(
        counts=[1, 1, 1, 1],
        bones=[0, 0, 1, 1],
        positions=[pos[0], pos[1], pos[2] - [0, 1, 0], pos[3] - [0, 1, 0]],
        normals=[norm[0]] * 4,
        weights=[1.0, 1.0, 1.0, 1.0],
    )
    p1 = vwmf.VwmPart(
        name="body_a",
        uv=uv0,
        tangents=tan,
        binormals=bn,
        colours=np.zeros((4, 4), np.float32),
        indices=indices,
        **packed,
    )
    p2 = vwmf.VwmPart(
        name="body_b",
        uv=uv0,
        tangents=tan,
        binormals=bn,
        colours=np.zeros((4, 4), np.float32),
        indices=indices,
        **packed,
    )
    att = vwmf.VwmAttachment(
        name="hat",
        bone=1,
        mesh=_make_arm_mesh(version=5, bone_index=None, diffuse="hat_diff.dds"),
    )
    floats, vec4s = armf.default_params()
    (tmp_path / "grenadier_lod0.variant_weighted_mesh").write_bytes(
        vwmf.save(
            vwmf.VwmFile(
                version=1,
                float_params=floats,
                vec4_params=vec4s,
                parts=[p1, p2],
                attachments=[att],
            )
        )
    )
    (tmp_path / "grenadier_lod1.variant_weighted_mesh").write_bytes(
        vwmf.save(
            vwmf.VwmFile(
                version=1,
                float_params=floats,
                vec4_params=vec4s,
                parts=[p1],
                attachments=[att],
            )
        )
    )

    backend.set_selection([skel_root])
    root, stats, warnings = import_vwm.import_file(
        backend,
        str(tmp_path / "grenadier_lod0.variant_weighted_mesh"),
        {
            "import_lods": "ALL",
            "create_helpers": False,
            "combine_lod_subobjects": True,
            "build_materials": True,
        },
    )
    assert root is None
    assert not warnings
    assert stats["lods"] == 2
    assert stats["meshes"] == 2

    lod0_node, lod1_node = stats["nodes"]
    assert lod0_node.name == "grenadier_lod01"
    assert lod1_node.name == "grenadier_lod02"
    assert lod0_node.hidden is False
    assert lod1_node.hidden is True

    np.testing.assert_array_equal(
        lod0_node.face_mat_ids, np.array([1, 1, 2, 2, 3, 3], dtype=np.int32)
    )
    # LOD1 has [body_a, hat] and shares LOD0's Multi/Sub-Object material -> hat maps to slot 3
    np.testing.assert_array_equal(
        lod1_node.face_mat_ids, np.array([1, 1, 3, 3], dtype=np.int32)
    )
    assert lod0_node.material["material_type"] == "MULTI_SUB"
    assert lod0_node.material["name"] == "grenadier"
    assert lod0_node.material["numsubs"] == 3
    assert lod0_node.material["sub_names"] == ["body_a", "body_b", "hat"]
    assert lod1_node.material is lod0_node.material
    assert lod0_node.skin is not None
    # Last 4 vertices belong to bone-1 rigid attachment transformed into combined skin weights
    assert len(lod0_node.skin[1]) == 12
    assert lod0_node.skin[1][-1] == [(1, pytest.approx(1.0))]


def test_rma_combine_lod_subobjects(tmp_path: Path) -> None:
    arm = armf.ArmFile(
        meshes=[
            _make_arm_mesh(version=5, bone_index=0, diffuse="wheel.dds"),
            _make_arm_mesh(version=5, bone_index=1, diffuse="barrel.dds"),
        ],
        trailing=af.save(_make_legacy_anim(version=af.SHOGUN2_NO_HEADER_VERSION, frames=2)),
    )
    src = tmp_path / "cannon.rigid_model_animation"
    src.write_bytes(armf.save(arm))

    backend = MockMaxBackend()
    root, stats, warnings = import_rma.import_file(
        backend,
        str(src),
        {
            "create_helpers": False,
            "combine_lod_subobjects": True,
            "build_materials": True,
            "import_as_editable_poly": True,
        },
    )
    assert root is None
    assert not warnings
    assert stats["meshes"] == 1
    assert stats["bones"] == 2
    node = stats["nodes"][0]
    assert node.name == "cannon_lod01"
    assert node.mesh_type == "EDITABLE_POLY"
    assert node.material["material_type"] == "MULTI_SUB"
    assert node.material["numsubs"] == 2
    np.testing.assert_array_equal(node.face_mat_ids, np.array([1, 1, 2, 2], dtype=np.int32))


def test_vmpf_combine_lod_subobjects_library_and_lod_ladder(tmp_path: Path) -> None:
    pos, norm, uv0, uv1, tan, bn, col, indices = _quad_geometry_game()
    raw0 = vf.encode_rigid_vertices(pos, norm, tan, bn, uv0, uv1, col)
    raw1 = vf.encode_rigid_vertices(pos + 0.5, norm, tan, bn, uv0, uv1, col)

    # 1. Named library with attach_skeleton=False does not bind Skin / parent
    lib_in = vf.VmpfFile(
        version=3,
        vertex_format=vf.VF_RIGID_NAMED,
        parts=[
            vf.VmpfPart(vertices=raw0, indices=indices.astype(np.uint16), name="hat_a", bone_index=0),
            vf.VmpfPart(vertices=raw1, indices=indices.astype(np.uint16), name="hat_b", bone_index=1),
        ],
        skeleton_name="man_shogun",
    )
    lib_src = tmp_path / "hats.variant_part_mesh"
    lib_src.write_bytes(vf.save(lib_in))

    backend = MockMaxBackend()
    skel_path = tmp_path / "man_shogun.anim"
    skel_path.write_bytes(af.save(_make_legacy_anim(version=1, frames=2)))
    skel_root, _, _ = import_anim.import_file(backend, str(skel_path))
    backend.set_selection([skel_root])

    root, stats, warnings = import_vmpf.import_file(
        backend,
        str(lib_src),
        {
            "create_helpers": False,
            "combine_lod_subobjects": True,
            "attach_skeleton": False,
        },
    )
    assert root is None
    assert not warnings
    assert stats["meshes"] == 1
    lib_node = stats["nodes"][0]
    assert lib_node.name == "hats_lod01"
    np.testing.assert_array_equal(lib_node.face_mat_ids, np.array([1, 1, 2, 2], dtype=np.int32))
    assert lib_node.skin is None

    # 2. Multi-LOD rigid VMPF -> hats_multi_lod01 (visible), hats_multi_lod02 (hidden)
    lod_vmpf = vf.VmpfFile(
        version=2,
        vertex_format=vf.VF_RIGID,
        parts=[
            vf.VmpfPart(vertices=raw0, indices=indices.astype(np.uint16)),
            vf.VmpfPart(vertices=raw1, indices=indices.astype(np.uint16)),
        ],
    )
    lod_src = tmp_path / "armor.variant_part_mesh"
    lod_src.write_bytes(vf.save(lod_vmpf))

    b2 = MockMaxBackend()
    _, lod_stats, _ = import_vmpf.import_file(
        b2,
        str(lod_src),
        {
            "create_helpers": False,
            "combine_lod_subobjects": True,
            "import_as_editable_poly": True,
        },
    )
    assert lod_stats["lods"] == 2
    n0, n1 = lod_stats["nodes"]
    assert n0.name == "armor_lod01" and n0.hidden is False and n0.mesh_type == "EDITABLE_POLY"
    assert n1.name == "armor_lod02" and n1.hidden is True


# ---------------------------------------------------------------------------
# 4. Multi-file per-layer imports across ARM, VWM, RMA, and VMPF
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("create_helpers", [True, False])
def test_arm_multifile_import_separate_layers_and_duplicate_stems(
    tmp_path: Path, create_helpers: bool
) -> None:
    d1 = tmp_path / "dir_a"
    d2 = tmp_path / "dir_b"
    d1.mkdir()
    d2.mkdir()
    f1 = d1 / "house.rigid_model"
    f2 = d1 / "tower.rigid_model"
    f3 = d2 / "house.rigid_model"

    arm = armf.ArmFile(
        meshes=[_make_arm_mesh(version=3, diffuse="wall.dds")],
        bounding_box=(0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
    )
    for fp in (f1, f2, f3):
        fp.write_bytes(armf.save(arm))

    backend = MockMaxBackend()
    roots, stats, warnings = import_arm.import_files(
        backend,
        [str(f1), str(f2), str(f3)],
        {"create_helpers": create_helpers, "build_materials": False},
    )
    assert not warnings
    assert stats["files"] == 3
    assert stats["meshes"] == 3
    assert (len(roots) == 3) if create_helpers else (roots == [])
    assert {"house", "tower", "house_2"} <= set(backend.layers.keys())
    if create_helpers:
        assert [r.layer_name for r in roots] == ["house", "tower", "house_2"]
        assert [n.layer_name for n in stats["nodes"]] == [
            "house_lod0",
            "tower_lod0",
            "house_2_lod0",
        ]
        assert backend.layers["house_lod0"]["parent"] == "house"
    else:
        assert [n.layer_name for n in stats["nodes"]] == ["house", "tower", "house_2"]


def test_vwm_multifile_import_deduplicates_sibling_lods(tmp_path: Path) -> None:
    backend = MockMaxBackend()
    bones = [af.AnimBone(name="b0", parent=-1)]
    t = np.zeros((1, 1, 3), dtype=np.float32)
    r = np.array([[[0, 0, 0, 1]]], dtype=np.float32)
    skel_path = tmp_path / "u.anim"
    skel_path.write_bytes(af.save(af.build_simple(1, "", 20.0, bones, t, r)))
    skel_root, _, _ = import_anim.import_file(backend, str(skel_path))

    pos, norm, uv0, _, tan, bn, _, indices = _quad_geometry_game()
    packed = vwmf.build_influences(
        counts=[1, 1, 1, 1],
        bones=[0, 0, 0, 0],
        positions=[pos[0], pos[1], pos[2], pos[3]],
        normals=[norm[0]] * 4,
        weights=[1.0, 1.0, 1.0, 1.0],
    )
    part = vwmf.VwmPart(
        name="body",
        uv=uv0,
        tangents=tan,
        binormals=bn,
        colours=np.zeros((4, 4), np.float32),
        indices=indices,
        **packed,
    )
    floats, vec4s = armf.default_params()
    vwm_bytes = vwmf.save(
        vwmf.VwmFile(version=1, float_params=floats, vec4_params=vec4s, parts=[part])
    )
    u_a_0 = tmp_path / "unit_a_lod0.variant_weighted_mesh"
    u_a_1 = tmp_path / "unit_a_lod1.variant_weighted_mesh"
    u_b_0 = tmp_path / "unit_b_lod0.variant_weighted_mesh"
    for fp in (u_a_0, u_a_1, u_b_0):
        fp.write_bytes(vwm_bytes)

    backend.set_selection([skel_root])
    roots, stats, warnings = import_vwm.import_files(
        backend,
        [str(u_a_0), str(u_a_1), str(u_b_0)],
        {"import_lods": "ALL", "build_materials": False},
    )
    assert not warnings
    assert stats["files"] == 2
    assert len(roots) == 2
    assert "unit_a" in backend.layers and "unit_b" in backend.layers
    assert "unit_a_lod0" in backend.layers and "unit_a_lod1" in backend.layers


def test_rma_and_vmpf_multifile_import(tmp_path: Path) -> None:
    # 1. Multi-file RMA binds each file to its own embedded skeleton (and skips missing clip on 2nd)
    rma_a = armf.ArmFile(
        meshes=[_make_arm_mesh(version=5, bone_index=1, diffuse="a.dds")],
        trailing=af.save(_make_legacy_anim(version=af.SHOGUN2_NO_HEADER_VERSION, frames=2)),
    )
    rma_b = armf.ArmFile(
        meshes=[_make_arm_mesh(version=5, bone_index=1, diffuse="b.dds")],
        trailing=b"",
    )
    rma_c = armf.ArmFile(
        meshes=[_make_arm_mesh(version=5, bone_index=1, diffuse="c.dds")],
        trailing=af.save(_make_legacy_anim(version=af.SHOGUN2_NO_HEADER_VERSION, frames=4)),
    )
    fa = tmp_path / "gun_a.rigid_model_animation"
    fb = tmp_path / "gun_b.rigid_model_animation"
    fc = tmp_path / "gun_c.rigid_model_animation"
    fa.write_bytes(armf.save(rma_a))
    fb.write_bytes(armf.save(rma_b))
    fc.write_bytes(armf.save(rma_c))

    b_rma = MockMaxBackend()
    roots, stats, warnings = import_rma.import_files(
        b_rma,
        [str(fa), str(fb), str(fc)],
        {"build_materials": False},
    )
    assert stats["files"] == 3
    assert stats["meshes"] == 3
    assert stats["frames"] == 4
    assert len(roots) == 3
    assert {"gun_a", "gun_b", "gun_c"} <= set(b_rma.layers.keys())
    # gun_b had no trailing clip, so it must NOT parent onto gun_a's skeleton
    assert b_rma.get_node_parent(stats["nodes"][1]).name == "gun_b_lod0"
    assert any("no trailing animation clip" in w for w in warnings)

    # 2. Multi-file VMPF
    pos, norm, uv0, uv1, tan, bn, col, indices = _quad_geometry_game()
    raw = vf.encode_rigid_vertices(pos, norm, tan, bn, uv0, uv1, col)
    vmpf_bytes = vf.save(
        vf.VmpfFile(
            version=2,
            vertex_format=vf.VF_RIGID,
            parts=[vf.VmpfPart(vertices=raw, indices=indices.astype(np.uint16))],
        )
    )
    va = tmp_path / "helm_a.variant_part_mesh"
    vb = tmp_path / "helm_b.variant_part_mesh"
    va.write_bytes(vmpf_bytes)
    vb.write_bytes(vmpf_bytes)

    b_vmpf = MockMaxBackend()
    v_roots, v_stats, v_warnings = import_vmpf.import_files(
        b_vmpf,
        [str(va), str(vb)],
        {"create_helpers": False},
    )
    assert not v_warnings
    assert v_stats["files"] == 2
    assert v_roots == []
    assert [n.layer_name for n in v_stats["nodes"]] == ["helm_a", "helm_b"]


# ---------------------------------------------------------------------------
# 5. Qt dialog options, gating, QSettings, tooltips, and dock routing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dlg_cls", "ext"),
    [
        (ImportArmDialog, ".rigid_model"),
        (ImportVmpfDialog, ".variant_part_mesh"),
        (ImportVwmDialog, ".variant_weighted_mesh"),
        (ImportRmaDialog, ".rigid_model_animation"),
    ],
)
def test_legacy_import_dialogs_multifile_combine_and_persistence(
    qtbot, tmp_path: Path, dlg_cls: type[QtWidgets.QDialog], ext: str
) -> None:
    backend = MockMaxBackend(system_unit_type="inches", system_unit_scale=1.0)
    ini_path = str(tmp_path / f"{dlg_cls.__name__}.ini")
    qs1 = QtCore.QSettings(ini_path, QtCore.QSettings.Format.IniFormat)

    p1 = str(tmp_path / f"one{ext}")
    p2 = str(tmp_path / f"two{ext}")
    dlg1 = dlg_cls(backend=backend, qsettings=qs1, initial_path=f"{p1};{p2}")  # type: ignore[call-arg]
    qtbot.addWidget(dlg1)
    _assert_all_interactive_widgets_have_tooltips(dlg1)

    assert dlg1.filepaths() == [p1, p2]  # type: ignore[attr-defined]
    assert dlg1.filepath() == p1  # type: ignore[attr-defined]
    assert dlg1.create_helpers_check.isChecked() is True  # type: ignore[attr-defined]
    assert dlg1.combine_lod_subobjects_check.isEnabled() is False  # type: ignore[attr-defined]
    assert dlg1.get_options()["combine_lod_subobjects"] is False  # type: ignore[attr-defined]

    # Uncheck helpers -> combine checkbox unlocks and persists across reopen
    dlg1.create_helpers_check.setChecked(False)  # type: ignore[attr-defined]
    assert dlg1.combine_lod_subobjects_check.isEnabled() is True  # type: ignore[attr-defined]
    dlg1.combine_lod_subobjects_check.setChecked(True)  # type: ignore[attr-defined]
    assert dlg1.get_options()["combine_lod_subobjects"] is True  # type: ignore[attr-defined]
    dlg1.accept()

    qs2 = QtCore.QSettings(ini_path, QtCore.QSettings.Format.IniFormat)
    dlg2 = dlg_cls(backend=backend, qsettings=qs2)  # type: ignore[call-arg]
    qtbot.addWidget(dlg2)
    assert dlg2.create_helpers_check.isChecked() is False  # type: ignore[attr-defined]
    assert dlg2.combine_lod_subobjects_check.isEnabled() is True  # type: ignore[attr-defined]
    assert dlg2.get_options()["combine_lod_subobjects"] is True  # type: ignore[attr-defined]


def test_dock_widget_legacy_multifile_routing(qtbot, monkeypatch, tmp_path: Path) -> None:
    backend = MockMaxBackend()
    qs = QtCore.QSettings(
        str(tmp_path / "dock.ini"), QtCore.QSettings.Format.IniFormat
    )
    dock = TotalWarDockWidget(backend=backend, qsettings=qs, interactive=False)
    qtbot.addWidget(dock)

    arm_bytes = armf.save(
        armf.ArmFile(
            meshes=[_make_arm_mesh(version=3, diffuse="wall.dds")],
            bounding_box=(0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
        )
    )
    arm_a = tmp_path / "arm_a.rigid_model"
    arm_b = tmp_path / "arm_b.rigid_model"
    arm_a.write_bytes(arm_bytes)
    arm_b.write_bytes(arm_bytes)

    pos, norm, uv0, uv1, tan, bn, col, indices = _quad_geometry_game()
    raw = vf.encode_rigid_vertices(pos, norm, tan, bn, uv0, uv1, col)
    vmpf_bytes = vf.save(
        vf.VmpfFile(
            version=2,
            vertex_format=vf.VF_RIGID,
            parts=[vf.VmpfPart(vertices=raw, indices=indices.astype(np.uint16))],
        )
    )
    vmpf_a = tmp_path / "vmpf_a.variant_part_mesh"
    vmpf_b = tmp_path / "vmpf_b.variant_part_mesh"
    vmpf_a.write_bytes(vmpf_bytes)
    vmpf_b.write_bytes(vmpf_bytes)

    bones = [af.AnimBone(name="b0", parent=-1)]
    t = np.zeros((1, 1, 3), dtype=np.float32)
    r = np.array([[[0, 0, 0, 1]]], dtype=np.float32)
    skel_path = tmp_path / "u.anim"
    skel_path.write_bytes(af.save(af.build_simple(1, "", 20.0, bones, t, r)))
    packed = vwmf.build_influences(
        counts=[1, 1, 1, 1],
        bones=[0, 0, 0, 0],
        positions=[pos[0], pos[1], pos[2], pos[3]],
        normals=[norm[0]] * 4,
        weights=[1.0, 1.0, 1.0, 1.0],
    )
    floats, vec4s = armf.default_params()
    vwm_bytes = vwmf.save(
        vwmf.VwmFile(
            version=1,
            float_params=floats,
            vec4_params=vec4s,
            parts=[
                vwmf.VwmPart(
                    name="body",
                    uv=uv0,
                    tangents=tan,
                    binormals=bn,
                    colours=np.zeros((4, 4), np.float32),
                    indices=indices,
                    **packed,
                )
            ],
        )
    )
    vwm_a = tmp_path / "vwm_a_lod0.variant_weighted_mesh"
    vwm_b = tmp_path / "vwm_b_lod0.variant_weighted_mesh"
    vwm_a.write_bytes(vwm_bytes)
    vwm_b.write_bytes(vwm_bytes)

    rma_bytes = armf.save(
        armf.ArmFile(
            meshes=[_make_arm_mesh(version=5, bone_index=0, diffuse="a.dds")],
            trailing=af.save(_make_legacy_anim(version=af.SHOGUN2_NO_HEADER_VERSION, frames=2)),
        )
    )
    rma_a = tmp_path / "rma_a.rigid_model_animation"
    rma_b = tmp_path / "rma_b.rigid_model_animation"
    rma_a.write_bytes(rma_bytes)
    rma_b.write_bytes(rma_bytes)

    for dlg_cls, paths in (
        (ImportArmDialog, [str(arm_a), str(arm_b)]),
        (ImportVmpfDialog, [str(vmpf_a), str(vmpf_b)]),
        (ImportRmaDialog, [str(rma_a), str(rma_b)]),
    ):
        monkeypatch.setattr(
            dlg_cls, "exec", lambda self: int(QtWidgets.QDialog.DialogCode.Accepted)
        )
        monkeypatch.setattr(dlg_cls, "filepaths", lambda self, p=paths: p)
        monkeypatch.setattr(dlg_cls, "filepath", lambda self, p=paths: p[0])

    monkeypatch.setattr(
        ImportVwmDialog, "exec", lambda self: int(QtWidgets.QDialog.DialogCode.Accepted)
    )
    monkeypatch.setattr(ImportVwmDialog, "filepaths", lambda self: [str(vwm_a), str(vwm_b)])
    monkeypatch.setattr(ImportVwmDialog, "filepath", lambda self: str(vwm_a))
    monkeypatch.setattr(
        ImportVwmDialog,
        "get_options",
        lambda self: {
            "import_lods": "ALL",
            "skeleton_path": str(skel_path),
            "hide_variants": True,
            "build_materials": False,
            "texture_root": "",
            "create_helpers": True,
            "combine_lod_subobjects": False,
            "import_as_editable_poly": False,
            "auto_unit_scale": True,
            "global_scale": 1.0,
        },
    )

    dock.action_import_arm()
    dock.action_import_vmpf()
    dock.action_import_vwm()
    dock.action_import_rma()

    for expected_layer in ("arm_a", "arm_b", "vmpf_a", "vmpf_b", "vwm_a", "vwm_b", "rma_a", "rma_b"):
        assert expected_layer in backend.layers

    log_text = dock.io_log.toPlainText()
    assert "Imported 2 ARM/Rigid files" in log_text
    assert "Imported 2 VMPF files" in log_text
    assert "Imported 2 VWM unit(s)" in log_text
    assert "Imported 2 RMA files" in log_text

    dock.close()
    startup._DOCK_INSTANCE = None
