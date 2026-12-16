"""Tests for Shogun 2 Grass Shader (.rigid_model_v2, material_type=3, v0-v3) import/export."""

from __future__ import annotations

import struct
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from max_rmv2 import export_rmv2, import_rmv2, materials, metadata, scene_layout
from max_rmv2.max_backend import LiveMaxBackend
from max_rmv2.ui.main_panel import TotalWarDockWidget
from tests.mock_max_backend import MockMaxBackend
from tests.test_max_normals import _FakeMaxRuntime, _FakePoint3
from tw_formats import rmv2_format as rf

_GRASS_TEX_ROOT = Path(__file__).resolve().parent / "Total War Unpacked Files" / "Shogun 2"
_GRASS_DIR = _GRASS_TEX_ROOT / "battleterrain" / "vegetation" / "climate" / "japan_deciduous" / "grass"
_GRASS_DT = np.dtype(
    [
        ("pos", "<f2", (4,)),
        ("uv", "<f4", (2,)),
        ("normal", "u1", (4,)),
        ("face_normal", "u1", (4,)),
        ("col", "u1", (4,)),
    ]
)

_VANILLA_SPECS: dict[str, tuple[int, list[tuple[float, int, int]]]] = {
    "forest_hi.rigid_model_v2": (15240, [(20.0, 258, 86), (40.0, 126, 42), (150.0, 42, 14)]),
    "forest_low.rigid_model_v2": (13980, [(35.0, 210, 70), (80.0, 132, 44), (180.0, 42, 14)]),
    "forest_med.rigid_model_v2": (8040, [(15.0, 102, 34), (33.0, 66, 22), (60.0, 18, 6)]),
    "grass_hi.rigid_model_v2": (10740, [(25.0, 186, 62), (50.0, 78, 26), (100.0, 12, 4)]),
    "grass_low.rigid_model_v2": (8040, [(22.0, 108, 36), (55.0, 66, 22), (100.0, 12, 4)]),
    "grass_med.rigid_model_v2": (9300, [(33.0, 126, 42), (88.0, 84, 28), (200.0, 18, 6)]),
    "mud.rigid_model_v2": (22800, [(20.0, 372, 124), (40.0, 234, 78), (60.0, 72, 24)]),
    "sand.rigid_model_v2": (6960, [(33.0, 78, 26), (55.0, 48, 16), (120.0, 24, 8)]),
}


def _geom_face_normals(pos: np.ndarray, indices: np.ndarray) -> np.ndarray:
    tris = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    p = np.asarray(pos, dtype=np.float64)
    raw = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
    lens = np.linalg.norm(raw, axis=1, keepdims=True)
    return raw / np.maximum(lens, 1e-12)


def test_vanilla_grass_binary_spec_and_byte_identical_roundtrip() -> None:
    if not _GRASS_DIR.is_dir():
        pytest.skip("Shogun 2 grass samples not present")

    for filename, (expected_size, lod_specs) in _VANILLA_SPECS.items():
        path = _GRASS_DIR / filename
        raw = path.read_bytes()
        assert len(raw) == expected_size, f"{filename} size mismatch"

        rmv = rf.load(raw)
        assert rmv.version == 2
        assert rmv.is_shogun2 is True
        assert rmv.skeleton_name == ""
        assert rmv.unknown_s2 == 0
        assert len(rmv.lods) == len(lod_specs) == 3

        for lod_idx, (lod, (exp_dist, exp_verts, exp_tris)) in enumerate(zip(rmv.lods, lod_specs)):
            assert lod.camera_distance == pytest.approx(exp_dist, abs=1e-5)
            assert len(lod.models) == 1
            model = lod.models[0]
            mat = model.material
            assert isinstance(mat, rf.Shogun2Material)
            assert mat.material_id == rf.MAT_S2_GRASS
            assert mat.vertex_format == rf.VF_S2_GRASS
            assert mat.shader_name == "rigid_default"
            assert mat.model_name == ""
            assert mat.bone_index is None
            assert mat.texture_paths == [
                "battleterrain/vegetation/climate/japan_deciduous/grass/grass"
            ]

            mesh = model.mesh
            assert mesh.vertex_count == exp_verts
            assert len(mesh.indices) == exp_tris * 3 == exp_verts
            assert np.array_equal(mesh.indices, np.arange(exp_verts, dtype=np.uint16))

            fn_geom = _geom_face_normals(mesh.positions, mesh.indices)
            fn_stored = mesh.extras["face_normal"][mesh.indices.reshape(-1, 3)[:, 0]]
            dots = (fn_geom * fn_stored).sum(axis=1)
            assert float(dots.min()) > 0.98, f"{filename} LOD{lod_idx} face_normal dot={dots.min()}"

        assert rf.save(rmv) == raw


@pytest.mark.parametrize(
    "unit_type,import_poly",
    [("inches", False), ("meters", True)],
)
def test_all_vanilla_grass_max_roundtrip(
    tmp_path: Path, unit_type: str, import_poly: bool
) -> None:
    if not _GRASS_DIR.is_dir():
        pytest.skip("Shogun 2 grass samples not present")

    for filename in sorted(_VANILLA_SPECS):
        src = _GRASS_DIR / filename
        vanilla_bytes = src.read_bytes()
        vanilla = rf.load(vanilla_bytes)

        backend = MockMaxBackend(system_unit_type=unit_type, system_unit_scale=1.0)
        root, stats, warnings = import_rmv2.import_file(
            backend,
            str(src),
            {
                "import_lods": "ALL",
                "build_materials": True,
                "texture_root": str(_GRASS_TEX_ROOT),
                "import_as_editable_poly": import_poly,
            },
        )
        assert root is not None
        assert stats["lods"] == 3
        assert stats["meshes"] == 3
        assert not warnings

        rs = metadata.read_root_settings(backend, root)
        assert rs is not None
        assert rs.version == 2
        meshes = scene_layout.mesh_nodes_under_root(backend, root)
        assert len(meshes) == 3
        for mnode in meshes:
            ms = metadata.read_mesh_settings(backend, mnode)
            assert ms.material_id == "shogun2_grass"
            assert ms.material_id_raw == rf.MAT_S2_GRASS
            assert ms.vertex_format == "S2_GRASS"
            assert ms.shader_name == "rigid_default"
            assert mnode.mesh_type == ("EDITABLE_POLY" if import_poly else "EDITABLE_MESH")

        dst = tmp_path / filename
        backend.set_selection([root])
        exp_stats, exp_warnings = export_rmv2.export_file(backend, str(dst))
        assert not exp_warnings

        out_bytes = dst.read_bytes()
        assert len(out_bytes) == len(vanilla_bytes), f"{filename} exported byte size drift"
        assert exp_stats["bytes"] == len(vanilla_bytes)

        # Verify raw Shogun 2 grass binary headers and Datablocks 1-6 match specification
        assert out_bytes[0:4] == b"RMV2"
        _, out_ver, out_lods = struct.unpack_from("<4sII", out_bytes, 0)
        assert (out_ver, out_lods) == (2, 3)
        assert out_bytes[0x0048:0x024C] == b"\x00" * 516
        gc0, _, _, lod0_off, _ = struct.unpack_from("<4If", out_bytes, 12)
        assert gc0 == 1
        assert lod0_off == 0x024C
        mat_type, mat_flags, _, v_off, v_cnt, i_off, i_cnt = struct.unpack_from(
            "<2H5I", out_bytes, lod0_off
        )
        assert (mat_type, mat_flags, v_off) == (3, 0, 0x0270)
        assert (i_off - v_off) // v_cnt == 28
        raw_verts = np.frombuffer(
            out_bytes, dtype=_GRASS_DT, count=v_cnt, offset=lod0_off + v_off
        )
        assert np.all(raw_verts["pos"][:, 3] == np.float16(1.0))
        assert np.all(raw_verts["normal"][:, 3] == 0)
        assert np.all(raw_verts["face_normal"][:, 3] == 0)
        assert np.array_equal(
            np.frombuffer(out_bytes, dtype="<u2", count=i_cnt, offset=lod0_off + i_off),
            np.arange(v_cnt, dtype=np.uint16),
        )

        # Reload via rf.load and compare all LOD attributes against vanilla
        out_rmv = rf.load(out_bytes)
        assert len(out_rmv.lods) == len(vanilla.lods)
        for v_lod, o_lod in zip(vanilla.lods, out_rmv.lods):
            assert o_lod.camera_distance == pytest.approx(v_lod.camera_distance, abs=1e-4)
            vm = v_lod.models[0]
            om = o_lod.models[0]
            assert om.material.material_id == rf.MAT_S2_GRASS
            assert om.material.vertex_format == rf.VF_S2_GRASS
            assert om.material.shader_name == "rigid_default"
            assert om.material.texture_paths == vm.material.texture_paths
            assert om.material.bone_index is None
            assert om.mesh.vertex_count == vm.mesh.vertex_count
            assert np.array_equal(om.mesh.indices, vm.mesh.indices)

            np.testing.assert_allclose(om.mesh.positions, vm.mesh.positions, atol=2e-3)
            np.testing.assert_allclose(om.mesh.uv0, vm.mesh.uv0, atol=1e-5)
            np.testing.assert_allclose(om.mesh.colours, vm.mesh.colours, atol=1.0 / 255.0 + 1e-6)

            v_n0 = vm.mesh.normals.astype(np.float64)
            o_n0 = om.mesh.normals.astype(np.float64)
            v_n0 /= np.maximum(np.linalg.norm(v_n0, axis=1, keepdims=True), 1e-12)
            o_n0 /= np.maximum(np.linalg.norm(o_n0, axis=1, keepdims=True), 1e-12)
            assert float((v_n0 * o_n0).sum(axis=1).min()) >= 0.99

            # NORMAL1 (face_normal) matches exported game triangle normal on front and back cards
            o_geom_fn = _geom_face_normals(om.mesh.positions, om.mesh.indices)
            o_fn1 = om.mesh.extras["face_normal"][om.mesh.indices.reshape(-1, 3)[:, 0]]
            o_fn1 = o_fn1 / np.maximum(np.linalg.norm(o_fn1, axis=1, keepdims=True), 1e-12)
            assert float((o_geom_fn * o_fn1).sum(axis=1).min()) >= 0.99

            v_bmin, v_bmax = vm.computed_bbox()
            o_bmin, o_bmax = om.computed_bbox()
            np.testing.assert_allclose(o_bmin, v_bmin, atol=2e-3)
            np.testing.assert_allclose(o_bmax, v_bmax, atol=2e-3)


def test_grass_combine_lods_without_helpers(tmp_path: Path) -> None:
    if not _GRASS_DIR.is_dir():
        pytest.skip("Shogun 2 grass samples not present")

    src = _GRASS_DIR / "grass_low.rigid_model_v2"
    backend = MockMaxBackend(system_unit_type="inches", system_unit_scale=1.0)
    backend.set_active_layer("GrassWorkLayer")

    root, stats, warnings = import_rmv2.import_file(
        backend,
        str(src),
        {
            "import_lods": "ALL",
            "create_helpers": False,
            "combine_lod_subobjects": True,
            "build_materials": True,
        },
    )
    assert root is None
    assert not warnings
    assert [n for n in backend.get_all_nodes() if n.kind in ("DUMMY", "POINT")] == []
    assert [n.name for n in stats["nodes"]] == [
        "grass_low_lod01",
        "grass_low_lod02",
        "grass_low_lod03",
    ]
    assert all(n.layer_name == "GrassWorkLayer" for n in stats["nodes"])
    assert stats["nodes"][0].hidden is False
    assert stats["nodes"][1].hidden is True
    assert stats["nodes"][2].hidden is True
    assert stats["nodes"][0].material["alpha_mode"] == "TRANSPARENT"

    # Re-export single combined LOD0 node cleanly as v2 Shogun 2 grass
    dst = tmp_path / "grass_low_lod01.rigid_model_v2"
    backend.set_selection([stats["nodes"][0]])
    export_rmv2.export_file(backend, str(dst), {"source": "SELECTED", "version": 2})
    out = rf.load(dst.read_bytes())
    assert len(out.lods) == 1
    assert out.lods[0].models[0].material.material_id == rf.MAT_S2_GRASS
    assert out.lods[0].models[0].material.vertex_format == rf.VF_S2_GRASS
    assert out.lods[0].models[0].mesh.vertex_count == 108


def test_grass_seasonal_texture_stem_and_preview() -> None:
    if not _GRASS_DIR.is_dir():
        pytest.skip("Shogun 2 grass samples not present")

    stem = "battleterrain/vegetation/climate/japan_deciduous/grass/grass"
    expected_su = str(_GRASS_DIR / "grass_su_diffuse.dds")

    assert materials.resolve_texture_path(stem, str(_GRASS_TEX_ROOT)) == expected_su
    assert materials.resolve_texture_path(stem, "", fallback_dir=str(_GRASS_DIR)) == expected_su

    # Verify both Scanline Standard (Legacy) and Arnold PhysicalMaterial previews
    for renderer, exp_mat_type in (
        ("Default_Scanline_Renderer", "STANDARD"),
        ("Arnold", "PHYSICAL"),
    ):
        backend = MockMaxBackend(renderer_name=renderer)
        root, _stats, warnings = import_rmv2.import_file(
            backend,
            str(_GRASS_DIR / "grass_low.rigid_model_v2"),
            {
                "import_lods": "FIRST",
                "build_materials": True,
                "texture_root": "",  # exercises local folder fallback_dir
            },
        )
        assert not warnings
        mnode = scene_layout.mesh_nodes_under_root(backend, root)[0]
        assert mnode.material["material_type"] == exp_mat_type
        assert mnode.material["base_color_path"] == expected_su
        assert mnode.material["alpha_mode"] == "TRANSPARENT"
        assert mnode.material["normal_path"] is None


def test_scratch_grass_custom_colors_v0_v1_v2_and_mirrored(tmp_path: Path) -> None:
    # Shared-vertex crossed card geometry authored in 3ds Max meters (unshared corners test)
    pos = np.array(
        [
            [-0.5, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.5, 0.0, 1.0],
            [-0.5, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    uv = np.array([[0.125, 0.75], [0.625, 0.75], [0.625, 0.25], [0.125, 0.25]], dtype=np.float32)
    # Non-white asymmetric tint + mid wind weight to catch any R/B BGRA swap
    col = np.tile(np.array([[0.8, 0.4, 0.2, 0.6]], dtype=np.float32), (4, 1))
    nrm = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (4, 1))

    # 1. Explicit non-white colour + version 0, 1, 2 check + single-field inference
    for version, only_mat_id in ((0, True), (1, False), (2, True)):
        backend = MockMaxBackend(system_unit_type="meters")
        node = backend.create_mesh_node(
            "custom_grass",
            pos,
            tris,
            uv0=uv,
            normals=nrm,
            colours=col,
        )
        ms = metadata.MeshSettings(
            material_id="shogun2_grass" if only_mat_id else "AUTO",
            vertex_format="AUTO" if only_mat_id else "S2_GRASS",
            shader_name="rigid_default",
            textures=[
                metadata.TextureSlot.from_int(
                    rf.TEXTURE_TYPE_DIFFUSE,
                    "battleterrain/vegetation/climate/japan_deciduous/grass/grass",
                )
            ],
            textures_initialized=True,
        )
        metadata.write_mesh_settings(backend, node, ms)
        dst = tmp_path / f"custom_v{version}.rigid_model_v2"
        backend.set_selection([node])
        _, warnings = export_rmv2.export_file(
            backend, str(dst), {"source": "SELECTED", "version": version}
        )
        assert not warnings

        blob = dst.read_bytes()
        lod0_off = struct.unpack_from("<4If", blob, 12)[3]
        assert lod0_off == (32 if version == 0 else 0x0224)
        v_off, v_cnt, _i_off, i_cnt = struct.unpack_from("<4I", blob, lod0_off + 8)
        assert v_off == (0x0270 if version >= 2 else 0x0230)
        assert (v_cnt, i_cnt) == (6, 6)  # 2 shared-vertex tris emitted as 6 unshared corners

        raw_verts = np.frombuffer(blob, dtype=_GRASS_DT, count=v_cnt, offset=lod0_off + v_off)
        # RGBA (0.8, 0.4, 0.2, 0.6) -> BGRA [51, 102, 204, 153]
        assert list(raw_verts["col"][0]) == [51, 102, 204, 153]

        reloaded = rf.load(blob)
        rm = reloaded.lods[0].models[0]
        assert rm.material.material_id == rf.MAT_S2_GRASS
        assert rm.material.vertex_format == rf.VF_S2_GRASS
        np.testing.assert_allclose(rm.mesh.colours, np.tile(col[0], (6, 1)), atol=1.0 / 255.0)
        geom_fn = _geom_face_normals(rm.mesh.positions, rm.mesh.indices)
        stored_fn = rm.mesh.extras["face_normal"][::3]
        stored_fn /= np.maximum(np.linalg.norm(stored_fn, axis=1, keepdims=True), 1e-12)
        assert float((geom_fn * stored_fn).sum(axis=1).min()) > 0.99

    # 2. Unpainted scratch grass (colours=None) must export white (1, 1, 1, 1), NOT black!
    #    And mirrored negative-X scale transform must preserve outward NORMAL1 winding.
    backend = MockMaxBackend(system_unit_type="meters")
    mirrored_mat = np.diag([-1.0, 1.0, 1.0, 1.0])
    node_unpainted = backend.create_mesh_node(
        "scratch_unpainted",
        pos,
        tris,
        uv0=uv,
        normals=nrm,
        colours=None,
        world_mat4=mirrored_mat,
    )
    metadata.write_mesh_settings(
        backend,
        node_unpainted,
        metadata.MeshSettings(
            material_id="shogun2_grass",
            vertex_format="S2_GRASS",
            textures=[
                metadata.TextureSlot.from_int(
                    rf.TEXTURE_TYPE_DIFFUSE,
                    "battleterrain/vegetation/climate/japan_deciduous/grass/grass",
                )
            ],
            textures_initialized=True,
        ),
    )
    dst_mir = tmp_path / "scratch_mirrored.rigid_model_v2"
    backend.set_selection([node_unpainted])
    _, mir_warnings = export_rmv2.export_file(
        backend, str(dst_mir), {"source": "SELECTED", "version": 2}
    )
    assert any("mirrored" in w.lower() for w in mir_warnings)
    mir_blob = dst_mir.read_bytes()
    lod0_off = struct.unpack_from("<4If", mir_blob, 12)[3]
    v_off = struct.unpack_from("<4I", mir_blob, lod0_off + 8)[0]
    raw_mir = np.frombuffer(mir_blob, dtype=_GRASS_DT, count=6, offset=lod0_off + v_off)
    assert np.all(raw_mir["col"] == 255)
    mir_rmv = rf.load(mir_blob)
    mir_m = mir_rmv.lods[0].models[0].mesh
    mir_geom = _geom_face_normals(mir_m.positions, mir_m.indices)
    mir_fn = mir_m.extras["face_normal"][::3]
    mir_fn /= np.maximum(np.linalg.norm(mir_fn, axis=1, keepdims=True), 1e-12)
    assert float((mir_geom * mir_fn).sum(axis=1).min()) > 0.99


def test_live_backend_alpha_only_channel_snapshot(monkeypatch, tmp_path: Path) -> None:
    """Painting Vertex Alpha (map channel -2) without RGB channel 0 keeps white RGB + wind alpha."""
    rt = _FakeMaxRuntime()
    fake_pymxs = types.ModuleType("pymxs")
    fake_pymxs.runtime = rt  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pymxs", fake_pymxs)

    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    tris = np.array([[0, 1, 2]], dtype=np.int32)
    backend = LiveMaxBackend()
    node = backend.create_mesh_node("alpha_grass", pos, tris)

    # Configure fake meshop: UV (ch 1) + Vertex Alpha (ch -2 = 0.35), NO RGB (ch 0 = False)
    rt.meshop = SimpleNamespace(
        setNumMaps=lambda *a, **kw: None,
        setMapSupport=lambda *a, **kw: None,
        setNumMapVerts=lambda *a, **kw: None,
        setNumMapFaces=lambda *a, **kw: None,
        setMapVert=lambda *a, **kw: None,
        setMapFace=lambda *a, **kw: None,
        getMapSupport=lambda _snap, ch: int(ch) in (1, -2),
        getNumMapVerts=lambda _snap, _ch: 3,
        getMapVert=lambda _snap, ch, _mvi: (
            _FakePoint3(0.35, 0.35, 0.35) if int(ch) == -2 else _FakePoint3(0.25, 0.75, 0.0)
        ),
        getMapFace=lambda _snap, _ch, _fi: _FakePoint3(1, 2, 3),
    )

    snap = backend.extract_mesh_snapshot(node)
    assert snap is not None
    assert snap["colours"] is not None
    np.testing.assert_allclose(snap["colours"][:, :3], 1.0, atol=1e-6)
    np.testing.assert_allclose(snap["colours"][:, 3], 0.35, atol=1e-6)


def test_ui_shogun2_grass_controls_and_tooltips(qtbot, tmp_path: Path) -> None:
    if not _GRASS_DIR.is_dir():
        pytest.skip("Shogun 2 grass samples not present")

    from PySide6 import QtCore

    backend = MockMaxBackend(system_unit_type="inches", system_unit_scale=1.0)
    qs = QtCore.QSettings(str(tmp_path / "grass_ui.ini"), QtCore.QSettings.Format.IniFormat)
    dock = TotalWarDockWidget(backend=backend, qsettings=qs, interactive=False)
    qtbot.addWidget(dock)

    # Verify v0, S2_GRASS, and shogun2_grass (3) appear in their dropdowns with tooltips
    assert dock.root_version_combo.findData(0, QtCore.Qt.ItemDataRole.UserRole) >= 0
    assert dock.mesh_vfmt_combo.findData("S2_GRASS", QtCore.Qt.ItemDataRole.UserRole) >= 0
    grass_mid_idx = dock.mesh_mat_id_combo.findData(
        "shogun2_grass", QtCore.Qt.ItemDataRole.UserRole
    )
    assert grass_mid_idx >= 0
    assert dock.btn_import_rmv2.toolTip().strip()
    assert dock.mesh_mat_id_combo.toolTip().strip()
    assert dock.mesh_vfmt_combo.toolTip().strip()

    # Create root + v2 + grass mesh -> populate defaults -> rebuild transparent preview
    dock.action_new_root()
    ver_idx = dock.root_version_combo.findData(2, QtCore.Qt.ItemDataRole.UserRole)
    dock.root_version_combo.setCurrentIndex(ver_idx)

    lods = scene_layout.lod_children(backend, dock._current_root, include_empty=True)
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    tris = np.array([[0, 1, 2]], dtype=np.int32)
    gnode = backend.create_mesh_node("grass_blade", pos, tris, parent=lods[0][1])
    backend.set_selection([gnode])
    dock.refresh_from_selection()

    dock.mesh_mat_id_combo.setCurrentIndex(grass_mid_idx)
    vfmt_idx = dock.mesh_vfmt_combo.findData("S2_GRASS", QtCore.Qt.ItemDataRole.UserRole)
    dock.mesh_vfmt_combo.setCurrentIndex(vfmt_idx)
    dock.pref_texture_root_edit.setText(str(_GRASS_TEX_ROOT))
    dock.pref_texture_root_edit.editingFinished.emit()
    dock._on_populate_default_textures()
    dock._on_rebuild_material_preview()

    ms = metadata.read_mesh_settings(backend, gnode)
    assert ms.material_id == "shogun2_grass"
    assert ms.vertex_format == "S2_GRASS"
    assert ms.textures[0].path == "battleterrain/vegetation/climate/japan_deciduous/grass/grass"
    assert gnode.material is not None
    assert gnode.material["base_color_path"] == str(_GRASS_DIR / "grass_su_diffuse.dds")
    assert gnode.material["alpha_mode"] == "TRANSPARENT"
