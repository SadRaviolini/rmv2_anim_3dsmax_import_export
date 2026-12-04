"""Comprehensive integration tests for Pre-Rome 2 formats, capabilities, and unit scaling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from max_rmv2 import (
    capabilities,
    export_anim,
    export_arm,
    export_rma,
    export_rmv2,
    export_vmpf,
    export_vwm,
    import_anim,
    import_arm,
    import_rma,
    import_rmv2,
    import_vmpf,
    import_vwm,
    math3d,
    metadata,
    scene_layout,
    skeleton,
)
from tests.mock_max_backend import MockMaxBackend
from tw_formats import anim_format as af
from tw_formats import arm_format as armf
from tw_formats import rmv2_format as rf
from tw_formats import vmpf_format as vf
from tw_formats import vwm_format as vwmf


def _quad_geometry_game(offset=(0.0, 0.0, 0.0)) -> tuple[np.ndarray, ...]:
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
    col = np.array(
        [
            [1.0, 0.5, 0.25, 1.0],
            [0.5, 1.0, 0.25, 1.0],
            [0.25, 0.5, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    return pos, norm, uv0, uv1, tan, bn, col, indices


def _make_legacy_anim(version: int = 1, frames: int = 4) -> af.AnimFile:
    bones = [
        af.AnimBone(name="root", parent=-1),
        af.AnimBone(name="upper", parent=0),
    ]
    trans = np.zeros((frames, 2, 3), dtype=np.float32)
    rots = np.zeros((frames, 2, 4), dtype=np.float32)
    rots[:, :, 3] = 1.0
    for f in range(frames):
        trans[f, 0] = [0.0, 0.5 + 0.1 * f, 0.0]
        trans[f, 1] = [0.0, 0.8, 0.2 * f]
        angle = 0.15 * f
        rots[f, 1] = [0.0, np.sin(angle * 0.5), 0.0, np.cos(angle * 0.5)]

    anim = af.build_simple(
        version=version,
        skeleton_name="",
        frame_rate=20.0,
        bones=bones,
        translations=trans,
        rotations=rots,
    )
    anim.events = [("FIRE_TIME", "0.25"), ("SOUND", "cannon")]
    return anim


# ---------------------------------------------------------------------------
# Capabilities
# ---------------------------------------------------------------------------


def test_capabilities_matrix_and_vertex_format_migration() -> None:
    assert "quality_level" in capabilities.collection_caps("RMV2", 8)
    assert "quality_level" not in capabilities.collection_caps("RMV2", 6)
    assert "attach_points" not in capabilities.collection_caps("RMV2", 2)
    assert "shader_params" in capabilities.collection_caps("VMPF", 3)
    assert "material_names" in capabilities.collection_caps("VMPF", 3)
    assert "material_names" not in capabilities.collection_caps("VMPF", 2)
    assert "shader_params" in capabilities.collection_caps("VWM", 1)
    assert "shader_params" not in capabilities.collection_caps("VWM", 0)
    assert capabilities.collection_caps("RIGID", 5) == set()

    s2_v1 = capabilities.object_caps("RMV2", 1)
    assert "shader_name" not in s2_v1
    assert "alpha_mode" not in s2_v1
    assert "shader_name" in capabilities.object_caps("RMV2", 2)

    arm_v5 = capabilities.object_caps("ARM", 5)
    assert {"textures", "matrix_index", "shader_params"} <= arm_v5
    assert "shader_params" not in capabilities.object_caps("ARM", 3)

    # VWM rigid attachment exposes ARM caps whereas skinned part only exposes matrix_index
    assert "shader_params" in capabilities.object_caps("VWM", 1, is_attachment=True)
    assert capabilities.object_caps("VWM", 1, is_attachment=False) == {"matrix_index"}

    backend = MockMaxBackend()
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    tris = np.array([[0, 1, 2]], dtype=np.int32)
    m = backend.create_mesh_node("part", pos, tris)
    metadata.write_mesh_settings(backend, m, metadata.MeshSettings(vertex_format="CINEMATIC"))
    changed = capabilities.convert_invalid_vertex_formats(backend, [m], "VMPF", 3)
    assert changed == ["part"]
    assert metadata.read_mesh_settings(backend, m).vertex_format == metadata.VMPF_RIGID


# ---------------------------------------------------------------------------
# Shogun 2 RMV2 (v1-3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("version", [1, 2, 3])
def test_shogun2_rmv2_roundtrip_and_inches(tmp_path: Path, version: int) -> None:
    backend = MockMaxBackend(system_unit_type="inches", system_unit_scale=1.0)

    # Import skeleton first
    anim = _make_legacy_anim(version=af.SHOGUN2_VERSION, frames=2)
    anim_path = tmp_path / "s2_skel.anim"
    anim_path.write_bytes(af.save(anim))
    skel_root, _, _ = import_anim.import_file(backend, str(anim_path))

    pos, norm, uv0, uv1, tan, bn, col, indices = _quad_geometry_game()
    mesh = rf.RmvMeshData.empty(len(pos), 0)
    mesh.positions = pos
    mesh.normals = norm
    mesh.uv0 = uv0
    mesh.uv1 = uv1
    mesh.tangents = tan
    mesh.binormals = bn
    mesh.colours = col
    mesh.indices = indices.astype(np.uint16)

    mat = rf.Shogun2Material.build(
        version=version,
        material_id=21,
        model_name="turret",
        shader_name="rigid_default" if version >= 2 else "",
        texture_paths=("textures/hull_diffuse.dds", "textures/hull_normal.dds"),
        bone_index=1,
        texture_slots=2,
    )
    mat.vertex_format = rf.VF_S2_STATIC_NO_UV2
    model = rf.RmvModel(
        material=mat,
        mesh=mesh,
        render_flag=1,
        shader_name=mat.shader_name,
    )
    rmv = rf.RmvFile(
        version=version,
        skeleton_name="",
        lods=[rf.RmvLod(camera_distance=120.0, lod_level=0, models=[model])],
    )
    src = tmp_path / f"ship_v{version}.rigid_model_v2"
    src.write_bytes(rf.save(rmv))

    backend.set_selection([skel_root])
    root, stats, warnings = import_rmv2.import_file(
        backend, str(src), {"build_materials": False}
    )
    assert stats["meshes"] == 1
    assert not warnings

    meshes = scene_layout.mesh_nodes_under_root(backend, root)
    assert len(meshes) == 1
    mnode = meshes[0]
    # Attached rigidly to bone 1 and scaled to Inches
    bone1 = skeleton.bone_nodes_by_index(backend, skel_root)[1]
    assert backend.get_node_parent(mnode) is bone1
    in_factor = math3d.meters_to_unit_factor("inches", 1.0)
    assert np.allclose(
        np.abs(mnode.positions).max(), in_factor, atol=1e-2
    )

    dst = tmp_path / f"ship_v{version}_out.rigid_model_v2"
    backend.set_selection([root])
    export_rmv2.export_file(backend, str(dst), {"version": version})

    out_rmv = rf.load(dst.read_bytes())
    assert out_rmv.version == version
    out_model = out_rmv.lods[0].models[0]
    assert isinstance(out_model.material, rf.Shogun2Material)
    assert out_model.material.bone_index == 1
    assert out_model.material.model_name == "turret"
    if version >= 2:
        assert out_model.material.shader_name == "rigid_default"
    assert np.allclose(out_model.mesh.positions, pos, atol=2e-3)


# ---------------------------------------------------------------------------
# Shogun 2 .anim (v0 headerless & v1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("version", [0, 1])
def test_shogun2_anim_v0_v1_roundtrip_with_inches(tmp_path: Path, version: int) -> None:
    anim = _make_legacy_anim(version=version, frames=4)
    src = tmp_path / f"clip_v{version}.anim"
    src.write_bytes(af.save(anim))

    backend = MockMaxBackend(system_unit_type="inches", system_unit_scale=1.0)
    skel_root, stats, _ = import_anim.import_file(backend, str(src))
    assert stats["bones"] == 2
    assert stats["frames"] == 4

    in_factor = math3d.meters_to_unit_factor("inches", 1.0)
    bone0 = skeleton.bone_nodes_by_index(backend, skel_root)[0]
    # Root bone translation at frame 0 is (0, 0.5, 0) in game -> (-0, -0, 0.5*39.37) in Max
    assert abs(float(backend.get_node_transform_mat4(bone0)[2, 3]) - 0.5 * in_factor) < 1e-4

    dst = tmp_path / f"clip_v{version}_out.anim"
    backend.set_selection([skel_root])
    export_anim.export_file(
        backend,
        str(dst),
        {"version": version, "mode": "ANIMATION", "frame_start": 0, "frame_end": 3},
    )

    out_anim = af.load(dst.read_bytes())
    assert out_anim.version == version
    assert out_anim.events == [("FIRE_TIME", "0.25"), ("SOUND", "cannon")]
    r_in = af.resolve_all(anim)
    r_out = af.resolve_all(out_anim)
    assert np.allclose(r_out.translations, r_in.translations, atol=1e-4)


# ---------------------------------------------------------------------------
# ARM & Rigid Model (v0-v5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("version", "is_rigid"),
    [(0, False), (1, False), (3, False), (5, False), (5, True)],
)
def test_arm_and_rigid_model_roundtrip_inches(
    tmp_path: Path, version: int, is_rigid: bool
) -> None:
    backend = MockMaxBackend(system_unit_type="inches", system_unit_scale=1.0)
    skel_root = None
    if not is_rigid:
        anim_path = tmp_path / "arm_skel.anim"
        anim_path.write_bytes(af.save(_make_legacy_anim(version=1, frames=2)))
        skel_root, _, _ = import_anim.import_file(backend, str(anim_path))
        backend.set_selection([skel_root])

    pos, norm, uv0, uv1, tan, bn, col, indices = _quad_geometry_game((0.2, 0.3, 0.4))
    floats, vec4s = armf.default_params() if version >= 4 else ([], [])
    tex = ["diffuse_tex", "", "", ""]
    if version >= 2:
        tex[1] = "normal_tex"
        tex[2] = "gloss_tex"

    am = armf.ArmMesh(
        version=version,
        textures=tex,
        texture_flags=[0, 0, 0],
        float_params=floats,
        vec4_params=vec4s,
        bone_index=None if is_rigid else 1,
        positions=pos,
        normals=norm,
        uv0=uv0,
        uv1=uv1,
        tangents=tan,
        binormals=bn,
        colours=col,
        indices=indices,
    )
    ext = ".rigid_model" if is_rigid else ".animatable_rigid_model"
    arm_in = armf.ArmFile(
        meshes=[am],
        bounding_box=armf.ArmFile(meshes=[am]).computed_bounding_box() if is_rigid else None,
    )
    src = tmp_path / f"prop_v{version}{ext}"
    src.write_bytes(armf.save(arm_in))

    root, stats, warnings = import_arm.import_file(
        backend, str(src), {"build_materials": False}
    )
    assert stats["version"] == version
    assert not warnings
    rs = metadata.read_root_settings(backend, root)
    assert rs is not None
    assert rs.container == ("RIGID" if is_rigid else "ARM")

    dst = tmp_path / f"prop_v{version}_out{ext}"
    backend.set_selection([root])
    export_arm.export_file(backend, str(dst), {"version": version})

    arm_out = armf.load(dst.read_bytes())
    assert arm_out.version == version
    m_out = arm_out.meshes[0]
    assert np.allclose(m_out.positions, pos, atol=1e-4)
    assert np.allclose(m_out.uv0, uv0, atol=1e-5)
    assert m_out.textures[0] == "diffuse_tex"
    if is_rigid:
        assert m_out.bone_index is None
        assert arm_out.bounding_box is not None
    else:
        assert m_out.bone_index == 1
    if version >= 4:
        assert len(m_out.float_params) == len(floats)


# ---------------------------------------------------------------------------
# VMPF (v0, v2, v3: Skinned, Rigid + Auto-LODs, Named Library)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("version", [0, 2, 3])
def test_vmpf_skinned_roundtrip_with_inches(tmp_path: Path, version: int) -> None:
    backend = MockMaxBackend(system_unit_type="inches", system_unit_scale=1.0)
    anim = _make_legacy_anim(version=1, frames=2)
    anim_path = tmp_path / "man_shogun.anim"
    anim_path.write_bytes(af.save(anim))
    skel_root, _, _ = import_anim.import_file(backend, str(anim_path))

    # Build a VMPF file with bone-local skinned vertices
    stride = 40 if version == 0 else 48
    n = 4
    raw = np.zeros((n, stride), dtype=np.uint8)
    halfs = raw.view(np.float16).reshape(n, -1)
    p0 = np.array([[0.1, 0.2, 0.3], [0.4, 0.2, 0.3], [0.4, 0.6, 0.3], [0.1, 0.6, 0.3]], dtype=np.float32)
    p1 = np.array([[0.05, 0.1, -0.1]] * n, dtype=np.float32)
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    halfs[:, 0:3] = p0.astype(np.float16)
    halfs[:, 3] = uv[:, 0].astype(np.float16)
    halfs[:, 4:7] = p1.astype(np.float16)
    halfs[:, 7] = uv[:, 1].astype(np.float16)
    halfs[:, 10:12] = np.float16(1.0)
    raw[:, 24:27] = vf.encode_direction(np.tile([[0.0, 0.0, 1.0]], (n, 1)))
    raw[:, 27] = 0
    raw[:, 28:31] = vf.encode_direction(np.tile([[0.0, 0.0, 1.0]], (n, 1)))
    raw[:, 31] = 1
    raw[:, 32:35] = vf.encode_direction(np.tile([[1.0, 0.0, 0.0]], (n, 1)))
    raw[:, 35] = 200
    raw[:, 36:39] = vf.encode_direction(np.tile([[0.0, 1.0, 0.0]], (n, 1)))

    part = vf.VmpfPart(vertices=raw, indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint16))
    floats, vec4s = armf.default_params()
    vmpf_in = vf.VmpfFile(
        version=version,
        vertex_format=vf.VF_SKINNED,
        parts=[part],
        skeleton_name="man_shogun",
        material_names=["mat_a", "mat_b", "mat_c"] if version == 3 else [],
        float_params=floats,
        vec4_params=vec4s,
    )
    src = tmp_path / f"torso_v{version}.variant_part_mesh"
    src.write_bytes(vf.save(vmpf_in))

    backend.set_selection([skel_root])
    root, stats, _ = import_vmpf.import_file(backend, str(src))
    assert stats["version"] == version
    assert stats["meshes"] == 1

    # Verify mesh positions are scaled in Inches and roughly > 10 units
    mesh_node = scene_layout.mesh_nodes_under_root(backend, root)[0]
    assert np.abs(mesh_node.positions).max() > 10.0

    dst = tmp_path / f"torso_v{version}_out.variant_part_mesh"
    backend.set_selection([root])
    export_vmpf.export_file(backend, str(dst), {"version": version})

    vmpf_out = vf.load(dst.read_bytes())
    assert vmpf_out.version == version
    assert vmpf_out.vertex_format == vf.VF_SKINNED
    # Compare skinned model-space vertices back in game metres!
    import_scale = math3d.resolve_import_scale(backend)
    frames_g = skeleton.bind_frames_in_game_space(
        backend, skel_root, scene_to_game_scale=1.0 / import_scale
    )
    pos_in_g, _, _ = vf.skin(vf.decode_vertices(vmpf_in, vmpf_in.parts[0]), frames_g)
    pos_out_g, _, _ = vf.skin(vf.decode_vertices(vmpf_out, vmpf_out.parts[0]), frames_g)
    assert np.allclose(pos_out_g, pos_in_g, atol=5e-3)


def test_vmpf_geometry_fallback_and_named_library(tmp_path: Path) -> None:
    # 1. Geometry fallback without skeleton
    pos, norm, uv0, uv1, tan, bn, col, indices = _quad_geometry_game()
    part_rigid = vf.VmpfPart(
        vertices=vf.encode_rigid_vertices(pos, norm, tan, bn, uv0, uv1, col),
        indices=indices.astype(np.uint16),
        name="helmet_a",
        material_names=["mat0", "mat1", ""],
        bone_index=2,
    )
    part_rigid_2 = vf.VmpfPart(
        vertices=vf.encode_rigid_vertices(pos + 0.5, norm, tan, bn, uv0, uv1, col),
        indices=indices.astype(np.uint16),
        name="helmet_b",
        material_names=["mat2", "", ""],
        bone_index=1,
    )
    lib_in = vf.VmpfFile(
        version=3,
        vertex_format=vf.VF_RIGID_NAMED,
        parts=[part_rigid, part_rigid_2],
        skeleton_name="man_shogun",
    )
    lib_src = tmp_path / "helmets.variant_part_mesh"
    lib_src.write_bytes(vf.save(lib_in))

    backend = MockMaxBackend()
    root, stats, _ = import_vmpf.import_file(backend, str(lib_src))
    assert stats["meshes"] == 2
    assert stats["vertex_format"] == vf.VF_RIGID_NAMED

    lib_dst = tmp_path / "helmets_out.variant_part_mesh"
    backend.set_selection([root])
    export_vmpf.export_file(backend, str(lib_dst), {"library": True, "version": 3})
    lib_out = vf.load(lib_dst.read_bytes())
    assert lib_out.vertex_format == vf.VF_RIGID_NAMED
    assert len(lib_out.parts) == 2
    assert lib_out.parts[0].name == "helmet_a"
    assert lib_out.parts[0].bone_index == 2
    assert lib_out.parts[1].material_names[0] == "mat2"


# ---------------------------------------------------------------------------
# VWM (v0/v1, companion LOD merge, variant hiding, 3-influence skinning, attachments)
# ---------------------------------------------------------------------------


def test_vwm_lod_merge_variants_attachments_and_inches(tmp_path: Path) -> None:
    backend = MockMaxBackend(system_unit_type="inches", system_unit_scale=1.0)
    bones = [
        af.AnimBone(name="b0", parent=-1),
        af.AnimBone(name="b1", parent=0),
        af.AnimBone(name="b2", parent=1),
    ]
    t = np.array([[[0, 0, 0], [0, 1, 0], [0.5, 0, 0]]], dtype=np.float32)
    r = np.tile(np.array([[[0, 0, 0, 1]]], dtype=np.float32), (1, 3, 1))
    skel_anim = af.build_simple(1, "", 20.0, bones, t, r)
    skel_path = tmp_path / "euro_skel.anim"
    skel_path.write_bytes(af.save(skel_anim))
    skel_root, _, _ = import_anim.import_file(backend, str(skel_path))

    # Build 3-influence skinned part + variant + ARM attachment
    pos, norm, uv0, uv1, tan, bn, col, indices = _quad_geometry_game()
    packed = vwmf.build_influences(
        counts=[3, 2, 1, 2],
        bones=[0, 1, 2, 0, 1, 2, 1, 2],
        positions=[
            pos[0], pos[0] - [0, 1, 0], pos[0] - [0.5, 1, 0],
            pos[1], pos[1] - [0, 1, 0],
            pos[2] - [0.5, 1, 0],
            pos[3] - [0, 1, 0], pos[3] - [0.5, 1, 0],
        ],
        normals=[norm[0]] * 8,
        weights=[0.5, 0.3, 0.2, 0.6, 0.4, 1.0, 0.7, 0.3],
    )
    p1 = vwmf.VwmPart(
        name="body01",
        uv=uv0,
        tangents=tan,
        binormals=bn,
        colours=np.zeros((4, 4), np.float32),
        indices=indices,
        **packed,
    )
    p2 = vwmf.VwmPart(
        name="body02",
        uv=uv0,
        tangents=tan,
        binormals=bn,
        colours=np.zeros((4, 4), np.float32),
        indices=indices,
        **packed,
    )
    att_mesh = armf.ArmMesh(
        version=5,
        textures=["sword_diff", "sword_norm", "sword_gloss", ""],
        float_params=armf.default_params()[0],
        vec4_params=armf.default_params()[1],
        bone_index=None,
        positions=pos,
        normals=norm,
        uv0=uv0,
        uv1=uv1,
        tangents=tan,
        binormals=bn,
        colours=col,
        indices=indices,
    )
    floats, vec4s = armf.default_params()
    vwm_lod0 = vwmf.VwmFile(
        version=1,
        float_params=floats,
        vec4_params=vec4s,
        parts=[p1, p2],
        attachments=[vwmf.VwmAttachment(name="sword", bone=1, mesh=att_mesh)],
    )
    vwm_lod1 = vwmf.VwmFile(
        version=1,
        float_params=floats,
        vec4_params=vec4s,
        parts=[p1],
        attachments=[],
    )
    p_lod0 = tmp_path / "soldier_lod0.variant_weighted_mesh"
    p_lod1 = tmp_path / "soldier_lod1.variant_weighted_mesh"
    p_lod0.write_bytes(vwmf.save(vwm_lod0))
    p_lod1.write_bytes(vwmf.save(vwm_lod1))

    backend.set_selection([skel_root])
    root, stats, warnings = import_vwm.import_file(
        backend, str(p_lod0), {"build_materials": False, "hide_variants": True}
    )
    assert stats["lods"] == 2
    assert not warnings

    lod0_node = scene_layout.lod_children(backend, root)[0][1]
    lod0_meshes = scene_layout.mesh_nodes_in_lod(backend, lod0_node)
    by_name = {backend.get_node_name(m): m for m in lod0_meshes}
    assert by_name["body01_lod0"].hidden is False
    assert by_name["body02_lod0"].hidden is True

    # Verify split_lods export under Inches recovers original coordinates & 3 influences
    out_base = tmp_path / "soldier_out.variant_weighted_mesh"
    backend.set_selection([root])
    export_vwm.export_file(backend, str(out_base), {"version": 1, "split_lods": True})

    out_lod0 = tmp_path / "soldier_out_lod0.variant_weighted_mesh"
    out_lod1 = tmp_path / "soldier_out_lod1.variant_weighted_mesh"
    assert out_lod0.is_file() and out_lod1.is_file()
    decoded = vwmf.load(out_lod0.read_bytes())
    assert len(decoded.parts) == 2
    assert len(decoded.attachments) == 1
    assert decoded.attachments[0].bone == 1
    assert decoded.attachments[0].mesh.textures[0] == "sword_diff"
    assert int(decoded.parts[0].influence_counts.max()) == 3

    import_scale = math3d.resolve_import_scale(backend)
    frames_g = skeleton.bind_frames_in_game_space(
        backend, skel_root, scene_to_game_scale=1.0 / import_scale
    )
    skinned_in, _, _ = vwmf.skin(p1, frames_g)
    skinned_out, _, _ = vwmf.skin(decoded.parts[0], frames_g)
    assert np.allclose(skinned_out, skinned_in, atol=1e-4)


# ---------------------------------------------------------------------------
# RMA (.rigid_model_animation)
# ---------------------------------------------------------------------------


def test_rma_roundtrip_with_inches(tmp_path: Path) -> None:
    pos, norm, uv0, uv1, tan, bn, col, indices = _quad_geometry_game()
    am = armf.ArmMesh(
        version=5,
        textures=["cannon_diff", "", "", ""],
        float_params=armf.default_params()[0],
        vec4_params=armf.default_params()[1],
        bone_index=1,
        positions=pos,
        normals=norm,
        uv0=uv0,
        uv1=uv1,
        tangents=tan,
        binormals=bn,
        colours=col,
        indices=indices,
    )
    anim = _make_legacy_anim(version=af.SHOGUN2_NO_HEADER_VERSION, frames=3)
    arm_in = armf.ArmFile(meshes=[am], trailing=af.save(anim))
    src = tmp_path / "cannon.rigid_model_animation"
    src.write_bytes(armf.save(arm_in))

    backend = MockMaxBackend(system_unit_type="inches", system_unit_scale=1.0)
    root, stats, warnings = import_rma.import_file(
        backend, str(src), {"build_materials": False}
    )
    assert stats["meshes"] == 1
    assert stats["bones"] == 2
    assert stats["frames"] == 3
    assert not warnings

    dst = tmp_path / "cannon_out.rigid_model_animation"
    backend.set_selection([root])
    exp_stats, exp_warnings = export_rma.export_file(
        backend, str(dst), {"version": 5, "frame_start": 0, "frame_end": 2}
    )
    assert exp_stats["frames"] == 3
    assert not exp_warnings

    arm_out = armf.load(dst.read_bytes(), allow_trailing=True)
    assert np.allclose(arm_out.meshes[0].positions, pos, atol=1e-4)
    anim_out = af.load(arm_out.trailing)
    assert anim_out.version == af.SHOGUN2_NO_HEADER_VERSION
    assert np.allclose(
        af.resolve_all(anim_out).translations,
        af.resolve_all(anim).translations,
        atol=1e-4,
    )
