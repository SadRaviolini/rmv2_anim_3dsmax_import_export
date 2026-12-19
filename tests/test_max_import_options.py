"""Tests for helperless imports, combined per-LOD meshes/materials, _lod0X naming, and multi-file RMV2 imports."""

from __future__ import annotations

import shutil
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from max_rmv2 import (
    import_arm,
    import_rma,
    import_rmv2,
    import_vmpf,
    import_vwm,
    materials,
    math3d,
    smoothing,
)
from max_rmv2.max_backend import LiveMaxBackend
from tests.mock_max_backend import MockMaxBackend
from tests.test_max_normals import _FakeMaxRuntime, _make_hard_24_vert_cube
from tw_formats import arm_format as armf
from tw_formats import rmv2_format as rf
from tw_formats import utils
from tw_formats import vmpf_format as vf
from tw_formats import vwm_format as vwmf

_BEECH_DIR = Path(__file__).resolve().parent / "Rome_2_Vegetation_Beech"


def _copy_beech_files(tmp_path: Path) -> tuple[Path, Path]:
    a = tmp_path / "Beech_A.rigid_model_v2"
    b = tmp_path / "Beech_B.rigid_model_v2"
    shutil.copy2(_BEECH_DIR / "beech_a.rigid_model_v2", a)
    shutil.copy2(_BEECH_DIR / "beech_b.rigid_model_v2", b)
    return a, b


def test_beech_a_without_helpers_imports_directly_to_active_layer(tmp_path: Path) -> None:
    beech_a, _ = _copy_beech_files(tmp_path)
    backend = MockMaxBackend(system_unit_type="inches", system_unit_scale=1.0)
    backend.set_active_layer("ArtistLayer")

    root, stats, warnings = import_rmv2.import_file(
        backend,
        str(beech_a),
        {
            "import_lods": "ALL",
            "build_materials": True,
            "create_helpers": False,
            "combine_lod_subobjects": False,
            "create_attach_empties": True,  # ignored when create_helpers=False
        },
    )
    assert root is None
    assert stats["lods"] == 4
    assert stats["meshes"] == 7
    assert not warnings

    # Zero Dummy or Point helpers created
    helpers = [n for n in backend.get_all_nodes() if n.kind in ("DUMMY", "POINT")]
    assert helpers == []

    # Active layer only — no extra LOD or root layers created
    assert set(backend.layers.keys()) == {"0", "ArtistLayer"}
    assert backend.layers["ArtistLayer"]["visible"] is True

    nodes = stats["nodes"]
    assert len(nodes) == 7
    assert all(n.layer_name == "ArtistLayer" for n in nodes)

    # LOD0 meshes visible, coarser LOD meshes hidden
    assert nodes[0].hidden is False
    assert nodes[1].hidden is False
    for coarser in nodes[2:]:
        assert coarser.hidden is True


@pytest.mark.parametrize(
    "import_as_poly,renderer_name,expected_mesh_type,expected_mat_type",
    [
        (False, "Arnold", "EDITABLE_MESH", "PHYSICAL"),
        (True, "Default_Scanline_Renderer", "EDITABLE_POLY", "STANDARD"),
    ],
)
def test_beech_a_combined_per_lod_meshes_mat_ids_multisub_and_normals(
    tmp_path: Path,
    import_as_poly: bool,
    renderer_name: str,
    expected_mesh_type: str,
    expected_mat_type: str,
) -> None:
    beech_a, _ = _copy_beech_files(tmp_path)
    raw_rmv = rf.load(beech_a.read_bytes())

    backend = MockMaxBackend(
        system_unit_type="inches",
        system_unit_scale=1.0,
        renderer_name=renderer_name,
    )
    backend.set_active_layer("ArtistLayer")

    root, stats, warnings = import_rmv2.import_file(
        backend,
        str(beech_a),
        {
            "import_lods": "ALL",
            "build_materials": True,
            "create_helpers": False,
            "combine_lod_subobjects": True,
            "import_as_editable_poly": import_as_poly,
        },
    )
    assert root is None
    assert not warnings
    assert stats["lods"] == 4
    assert stats["meshes"] == 4

    # Zero helpers and no extra layers
    assert [n for n in backend.get_all_nodes() if n.kind in ("DUMMY", "POINT")] == []
    assert set(backend.layers.keys()) == {"0", "ArtistLayer"}

    nodes = stats["nodes"]
    assert [n.name for n in nodes] == [
        "Beech_A_lod01",
        "Beech_A_lod02",
        "Beech_A_lod03",
        "Beech_A_lod04",
    ]
    assert all(n.layer_name == "ArtistLayer" for n in nodes)
    assert all(n.mesh_type == expected_mesh_type for n in nodes)

    # Visibility: _lod01 visible, _lod02.._lod04 hidden, active layer visible
    assert nodes[0].hidden is False
    assert all(n.hidden is True for n in nodes[1:])
    assert backend.layers["ArtistLayer"]["visible"] is True

    # Expected per-LOD subobject triangle counts
    expected_sub_tris = [
        [1719, 952],
        [1033, 953],
        [386, 952],
        [2],
    ]
    for lod_idx, (node, sub_counts) in enumerate(zip(nodes, expected_sub_tris)):
        total_faces = sum(sub_counts)
        assert len(node.tris) == total_faces
        assert node.face_mat_ids is not None
        assert len(node.face_mat_ids) == total_faces
        assert node.smoothing_groups is not None
        assert len(node.smoothing_groups) == total_faces

        # Check exact 1-based Material IDs per combined subobject element
        offset = 0
        for sub_idx, cnt in enumerate(sub_counts):
            expected_id = sub_idx + 1
            np.testing.assert_array_equal(
                node.face_mat_ids[offset : offset + cnt],
                np.full((cnt,), expected_id, dtype=np.int32),
            )
            offset += cnt

        # Multi/Sub-Object material shared across non-billboard LODs (LOD0-LOD2);
        # unique standalone material for billboard LOD3
        assert node.material is not None
        if len(sub_counts) > 1:
            assert node.material["material_type"] == "MULTI_SUB"
            assert node.material["name"] == "Beech_A"
            assert node.material["numsubs"] == len(sub_counts)
            assert node.material["material_ids"] == [1, 2]
            assert len(node.material["sub_materials"]) == len(sub_counts)
            for sub_m in node.material["sub_materials"]:
                assert sub_m["material_type"] == expected_mat_type
        else:
            assert node.material["material_type"] == expected_mat_type

        # Verify explicit normals and per-element SGs survived combining verbatim
        snap = backend.extract_mesh_snapshot(node)
        assert snap is not None
        models = raw_rmv.lods[lod_idx].models
        if lod_idx < 3:
            assert node.explicit_normals_applied is True
            # Concatenate expected normalized Max-space per-vertex normals for both elements
            exp_v_nrms = np.concatenate(
                [
                    utils.normalize_rows(math3d.game_to_max_points(m.mesh.normals))
                    for m in models
                ],
                axis=0,
            )
            np.testing.assert_allclose(
                snap["normals"], exp_v_nrms[snap["loop_vidx"]], atol=0.025
            )
            # Combined LOD02 preserves multi-SG bark (5 masks) & uniform leaf cards ({1})
            if lod_idx == 1:
                bark_sgs = {int(v) for v in node.smoothing_groups[: sub_counts[0]]}
                leaf_sgs = {int(v) for v in node.smoothing_groups[sub_counts[0] :]}
                assert len(bark_sgs) == 5
                assert leaf_sgs == {1}
        else:
            # LOD3 billboard has PositionUV without normals -> SG fallback {1}
            assert {int(v) for v in node.smoothing_groups} == {1}

    # LOD0, LOD1, LOD2 share the exact same Multi/Sub-Object material instance;
    # LOD3 billboard has its own unique material (different material_id & vertex format).
    assert nodes[0].material is nodes[1].material
    assert nodes[1].material is nodes[2].material
    assert nodes[3].material is not nodes[0].material


def test_rmv2_multi_file_import_creates_separate_layers_with_and_without_helpers(
    tmp_path: Path,
) -> None:
    beech_a, beech_b = _copy_beech_files(tmp_path)

    # 1. With helpers enabled: separate per-file root layers + nested LOD sub-layers
    b_helpers = MockMaxBackend(system_unit_type="inches", system_unit_scale=1.0)
    roots, stats, warnings = import_rmv2.import_files(
        b_helpers,
        [str(beech_a), str(beech_b)],
        {"import_lods": "ALL", "build_materials": False, "create_helpers": True},
    )
    assert not warnings
    assert stats["files"] == 2
    assert len(roots) == 2
    assert stats["meshes"] == 14

    for stem in ("Beech_A", "Beech_B"):
        assert stem in b_helpers.layers
        assert b_helpers.layers[stem]["parent"] is None
        for i in range(4):
            lod_layer = f"{stem}_lod{i}"
            assert lod_layer in b_helpers.layers
            assert b_helpers.layers[lod_layer]["parent"] == stem
            assert b_helpers.layers[lod_layer]["visible"] is (i == 0)

    # 2. Without helpers + combined per-LOD: 0 helpers, separate Beech_A and Beech_B layers
    b_no_helpers = MockMaxBackend(system_unit_type="inches", system_unit_scale=1.0)
    b_no_helpers.set_active_layer("DefaultWorkLayer")
    roots2, stats2, warnings2 = import_rmv2.import_files(
        b_no_helpers,
        [str(beech_a), str(beech_b)],
        {
            "import_lods": "ALL",
            "build_materials": True,
            "create_helpers": False,
            "combine_lod_subobjects": True,
        },
    )
    assert not warnings2
    assert roots2 == []
    assert stats2["files"] == 2
    assert stats2["meshes"] == 8
    assert [n for n in b_no_helpers.get_all_nodes() if n.kind in ("DUMMY", "POINT")] == []

    assert set(b_no_helpers.layers.keys()) == {"0", "DefaultWorkLayer", "Beech_A", "Beech_B"}
    a_names = sorted(n.name for n in b_no_helpers.layers["Beech_A"]["nodes"])
    b_names = sorted(n.name for n in b_no_helpers.layers["Beech_B"]["nodes"])
    assert a_names == ["Beech_A_lod01", "Beech_A_lod02", "Beech_A_lod03", "Beech_A_lod04"]
    assert b_names == ["Beech_B_lod01", "Beech_B_lod02", "Beech_B_lod03", "Beech_B_lod04"]


def test_legacy_importers_without_helpers_import_to_active_layer(tmp_path: Path) -> None:
    pos = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    nrm = np.tile(np.array([[0, 0, 1]], dtype=np.float32), (4, 1))
    tan = np.tile(np.array([[1, 0, 0]], dtype=np.float32), (4, 1))
    bn = np.tile(np.array([[0, 1, 0]], dtype=np.float32), (4, 1))
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    col = np.ones((4, 4), dtype=np.float32)
    tris = np.array([0, 1, 2, 0, 2, 3], dtype=np.int32)

    # ARM
    am = armf.ArmMesh(
        version=3,
        textures=["diff.dds", "", "", ""],
        texture_flags=[0, 0, 0],
        float_params=[],
        vec4_params=[],
        bone_index=None,
        positions=pos,
        normals=nrm,
        uv0=uv,
        uv1=uv,
        tangents=tan,
        binormals=bn,
        colours=col,
        indices=tris,
    )
    arm = armf.ArmFile(meshes=[am], bounding_box=None)
    arm_path = tmp_path / "prop.animatable_rigid_model"
    arm_path.write_bytes(armf.save(arm))

    b_arm = MockMaxBackend()
    b_arm.set_active_layer("LegacyActive")
    r_arm, s_arm, _ = import_arm.import_file(
        b_arm, str(arm_path), {"create_helpers": False, "build_materials": False}
    )
    assert r_arm is None
    assert len(s_arm["nodes"]) == 1
    assert [n for n in b_arm.get_all_nodes() if n.kind in ("DUMMY", "POINT")] == []
    assert set(b_arm.layers.keys()) == {"0", "LegacyActive"}
    assert s_arm["nodes"][0].layer_name == "LegacyActive"

    # VMPF
    vmpf_obj = vf.VmpfFile(
        version=3,
        skeleton_name="",
        vertex_format=vf.VF_RIGID_NAMED,
        parts=[
            vf.VmpfPart(
                vertices=vf.encode_rigid_vertices(pos, nrm, tan, bn, uv, uv, col),
                indices=tris.astype(np.uint16),
                name="helmet",
                material_names=["mat0", "", ""],
                bone_index=-1,
            )
        ],
    )
    vmpf_path = tmp_path / "helmet.variant_part_mesh"
    vmpf_path.write_bytes(vf.save(vmpf_obj))

    b_vmpf = MockMaxBackend()
    b_vmpf.set_active_layer("LegacyActive")
    r_vmpf, s_vmpf, _ = import_vmpf.import_file(
        b_vmpf, str(vmpf_path), {"create_helpers": False, "attach_skeleton": False}
    )
    assert r_vmpf is None
    assert len(s_vmpf["nodes"]) == 1
    assert [n for n in b_vmpf.get_all_nodes() if n.kind in ("DUMMY", "POINT")] == []
    assert set(b_vmpf.layers.keys()) == {"0", "LegacyActive"}
    assert s_vmpf["nodes"][0].layer_name == "LegacyActive"

    # VWM (attachments only so no skeleton required)
    floats, vec4s = armf.default_params()
    att_mesh = armf.ArmMesh(
        version=5,
        textures=["diff.dds", "", "", ""],
        float_params=floats,
        vec4_params=vec4s,
        bone_index=None,
        positions=pos,
        normals=nrm,
        uv0=uv,
        uv1=uv,
        tangents=tan,
        binormals=bn,
        colours=col,
        indices=tris,
    )
    vwm_obj = vwmf.VwmFile(
        version=1,
        float_params=floats,
        vec4_params=vec4s,
        parts=[],
        attachments=[vwmf.VwmAttachment(name="musket", bone=0, mesh=att_mesh)],
    )
    vwm_path = tmp_path / "unit.variant_weighted_mesh"
    vwm_path.write_bytes(vwmf.save(vwm_obj))

    b_vwm = MockMaxBackend()
    b_vwm.set_active_layer("LegacyActive")
    r_vwm, s_vwm, _ = import_vwm.import_file(
        b_vwm,
        str(vwm_path),
        {"create_helpers": False, "build_materials": False, "import_lods": "SINGLE"},
    )
    assert r_vwm is None
    assert len(s_vwm["nodes"]) == 1
    assert [n for n in b_vwm.get_all_nodes() if n.kind in ("DUMMY", "POINT")] == []
    assert set(b_vwm.layers.keys()) == {"0", "LegacyActive"}
    assert s_vwm["nodes"][0].layer_name == "LegacyActive"

    # RMA (mesh-only clip)
    rma_path = tmp_path / "cannon.rigid_model_animation"
    rma_path.write_bytes(armf.save(arm))

    b_rma = MockMaxBackend()
    b_rma.set_active_layer("LegacyActive")
    r_rma, s_rma, _ = import_rma.import_file(
        b_rma,
        str(rma_path),
        {"create_helpers": False, "import_skeleton": False, "build_materials": False},
    )
    assert r_rma is None
    assert len(s_rma["nodes"]) == 1
    assert [n for n in b_rma.get_all_nodes() if n.kind in ("DUMMY", "POINT")] == []
    assert set(b_rma.layers.keys()) == {"0", "LegacyActive"}
    assert s_rma["nodes"][0].layer_name == "LegacyActive"


class _FakeLayer:
    def __init__(self, name: str) -> None:
        self.name = name
        self.on = True
        self.parent: _FakeLayer | None = None

    def setParent(self, parent: _FakeLayer) -> None:
        self.parent = parent


class _FakeMultiMaterial:
    def __init__(self, numsubs: int = 1, name: str = "") -> None:
        self.class_name = "Multimaterial"
        self.name = name
        self._numsubs = int(numsubs)
        self.materialList: list[object] = [None] * self._numsubs
        self.names: list[str] = [""] * self._numsubs
        self.materialIDList: list[int] = list(range(1, self._numsubs + 1))
        self.mapEnabled: list[bool] = [True] * self._numsubs

    @property
    def numsubs(self) -> int:
        return self._numsubs

    @numsubs.setter
    def numsubs(self, value: int) -> None:
        n = int(value)
        self._numsubs = n
        self.materialList = (self.materialList + [None] * n)[:n]
        self.names = (self.names + [""] * n)[:n]
        self.materialIDList = (self.materialIDList + list(range(1, n + 1)))[:n]
        self.mapEnabled = (self.mapEnabled + [True] * n)[:n]


class _ExtendedFakeMaxRuntime(_FakeMaxRuntime):
    def __init__(self, *, renderer_name: str = "Arnold") -> None:
        super().__init__(renderer_name=renderer_name)
        self.set_mat_id_calls: list[tuple[int, int]] = []
        self._layers: dict[str, _FakeLayer] = {"0": _FakeLayer("0")}
        cur_layer = _FakeLayer("ArtistLayer")
        self._layers["ArtistLayer"] = cur_layer

        def _get_layer(name: str):
            return self._layers.get(str(name))

        def _new_layer(name: str):
            lyr = _FakeLayer(str(name))
            self._layers[str(name)] = lyr
            return lyr

        self.LayerManager = SimpleNamespace(
            current=cur_layer,
            getLayerFromName=_get_layer,
            newLayerFromName=_new_layer,
        )

    def setFaceMatID(self, node, face_1: int, mat_id_1: int) -> None:
        if not hasattr(node, "face_mat_ids"):
            node.face_mat_ids = {}
        node.face_mat_ids[int(face_1)] = int(mat_id_1)
        self.set_mat_id_calls.append((int(face_1), int(mat_id_1)))

    def BitmapTexture(self, **kwargs) -> SimpleNamespace:
        return SimpleNamespace(class_name="Bitmaptexture", **kwargs)

    def Normal_Bump(self, **kwargs) -> SimpleNamespace:
        return SimpleNamespace(class_name="Normal_Bump", **kwargs)

    def PhysicalMaterial(self, **kwargs) -> SimpleNamespace:
        return SimpleNamespace(class_name="PhysicalMaterial", **kwargs)

    def Standardmaterial(self, **kwargs) -> SimpleNamespace:
        return SimpleNamespace(class_name="Standardmaterial", **kwargs)

    def Multimaterial(self, numsubs: int = 1, name: str = "") -> _FakeMultiMaterial:
        return _FakeMultiMaterial(numsubs=numsubs, name=name)

    def showTextureMap(self, mat: object, flag: bool = True) -> None:
        self.show_texture_calls.append((mat, bool(flag)))


def test_live_backend_mat_ids_layer_parenting_and_multisub_material(
    monkeypatch, tmp_path: Path
) -> None:
    rt = _ExtendedFakeMaxRuntime(renderer_name="Default_Scanline_Renderer")
    fake_pymxs = types.ModuleType("pymxs")
    fake_pymxs.runtime = rt  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pymxs", fake_pymxs)
    backend = LiveMaxBackend()

    assert backend.get_active_layer_name() == "ArtistLayer"
    child_layer = backend.ensure_layer("Beech_A_lod0", visible=True, parent_layer="Beech_A")
    assert child_layer.parent is rt._layers["Beech_A"]

    pos, tris, nrm = _make_hard_24_vert_cube()
    mat_ids = np.array([1 if i < 6 else 2 for i in range(len(tris))], dtype=np.int32)
    sgs = smoothing.compute_smoothing_groups(pos, tris, nrm)
    node = backend.create_mesh_node(
        "Beech_A_lod01",
        pos,
        tris,
        normals=nrm,
        smoothing_groups=sgs,
        import_as_editable_poly=True,
        face_mat_ids=mat_ids,
    )
    assert node.is_poly is True
    assert rt.convert_poly_calls == 1
    assert len(node.face_mat_ids) == len(tris)
    assert [node.face_mat_ids[i + 1] for i in range(6)] == [1] * 6
    assert [node.face_mat_ids[i + 1] for i in range(6, 12)] == [2] * 6

    snap = backend.extract_mesh_snapshot(node)
    assert snap is not None
    np.testing.assert_allclose(snap["normals"], nrm[tris.ravel()], atol=1e-6)

    # Scanline renderer -> Multimaterial containing Standardmaterial sub-materials
    (tmp_path / "bark.dds").write_bytes(b"DDS ")
    (tmp_path / "leaf.dds").write_bytes(b"DDS ")
    mm = materials.build_multi_sub_material(
        backend,
        "Beech_A_lod01",
        [
            (1, "bark", [(0, "bark.dds")], "OPAQUE"),
            (2, "leaf", [(0, "leaf.dds")], "TRANSPARENT"),
        ],
        texture_root=str(tmp_path),
    )
    assert mm.class_name == "Multimaterial"
    assert mm.name == "Beech_A_lod01"
    assert mm.numsubs == 2
    assert mm.names == ["bark", "leaf"]
    assert mm.materialIDList == [1, 2]
    assert mm.mapEnabled == [True, True]
    assert mm.materialList[0].class_name == "Standardmaterial"
    assert mm.materialList[1].class_name == "Standardmaterial"
    assert mm.materialList[1].twoSided is True
