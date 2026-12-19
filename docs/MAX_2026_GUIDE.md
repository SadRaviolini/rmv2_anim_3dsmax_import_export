# Total War RMV2, Pre-Rome 2 & Anim Tools for Autodesk 3ds Max 2026

A Python / PySide6 / NumPy plugin for Autodesk **3ds Max 2025 / 2026** that imports and exports Total War models, unit parts, and animations from **Empire** through **Warhammer III**:

- **`.rigid_model_v2` / `.tree_mesh` / `.collision`**: versions `v0–v3` (Shogun 2 models, vegetation/trees & companion `.collision`, ground-clutter grass shader / Rome II 3D UI) and `v5–v8` (Rome II, Attila, Thrones of Britannia, Three Kingdoms, Troy, Warhammer I–III, Pharaoh)
- **`.anim`**: versions `v0` (headerless Shogun 2 / Empire / Napoleon), `v1` (Shogun 2 / Empire / Napoleon), and `v4–v8` (Rome II through Warhammer III)
- **`.animatable_rigid_model` & `.rigid_model`** (`v0–v5`): Empire, Napoleon, and Shogun 2 rigid props, buildings & jointed siege/ship assemblies (with proper ARGB <-> RGBA vertex colour mapping and `buildings/aaa_textures/` preview resolution)
- **`.windows_model`** (`v1–v5`, vanilla `v4/v5`): Empire, Napoleon, and Shogun 2 building window/door sub-object containers (preserving exact part names like `windowa01_mat_0` / `doora01_mat_0`, ARGB vertex colours, UV0/UV1, texture slots, shader parameters, and overall AABB footer)
- **`.variant_part_mesh`** (`v0, v2, v3`): Shogun 2 skinned unit parts, rigid LODs, and named prop libraries
- **`.variant_weighted_mesh`** (`v0, v1`): Empire and Napoleon multi-influence unit parts (with companion `_lodN` discovery/merging, variant hiding, and rigid ARM attachments)
- **`.rigid_model_animation`**: combined ARM meshes plus embedded headerless `.anim` clip

---

## Automatic Unit Scale Conversion (Metres <-> 3ds Max System Units)

Total War binary formats store positions and animation translations in **metres**. Because 3ds Max defaults to **Inches** (`1 m = 39.37007874... inches`), every importer, exporter, dialog, and panel now supports **Auto-convert Units (Metres <-> 3ds Max System Units)** (enabled by default and saved via `QSettings`):

- Queries `units.SystemType` and `units.SystemScale` (`Inches`, `Feet`, `Miles`, `Millimeters`, `Centimeters`, `Meters`, `Kilometers`) automatically on import and export.
- Scales helper sizes (`Dummy` roots/LODs/skeletons and `Point` attachment helpers) proportionally so viewport gizmos stay sensibly sized regardless of scene units.
- Stacking **Global Scale** (`1.0` default) lets you add an extra manual multiplier on top of unit conversion, or uncheck **Auto-convert Units** for raw `1:1` metre units.

---

## Normals & 3ds Max Smoothing Groups

- Imported `.rigid_model_v2` (and legacy `.animatable_rigid_model` / `.rigid_model` / `.windows_model` / `.variant_part_mesh` / `.variant_weighted_mesh` / `.rigid_model_animation`) meshes automatically receive both **32-bit 3ds Max smoothing groups** and **explicit vertex normals** (`MeshNormalSpec` baked via `Edit_Normals`).
- The smoothing-group solver welds coincident vertices across split UV seams and hard edges (independently of scene unit scale), separates hard creases and double-sided cards, assigns multi-bit masks on partial-crease slit islands, and falls back to geometric dihedral angles when a vertex format carries no normals (such as `VF_POSITION16`).
- By default meshes import as `Editable_Mesh` (preserving both smoothing groups and explicit vertex normals verbatim). Enable **Import as Editable Poly** in any mesh import dialog (`RMV2`, `ARM`/`RIGID`, `WINDOWS`, `VMPF`, `VWM`, or `RMA`) to convert imported meshes cleanly to `Editable_Poly` after baking smoothing groups and explicit normals.
- When material creation is enabled, imported meshes and shader previews automatically create **Standard (Legacy)** (`Standardmaterial`) materials when the active 3ds Max renderer is **Scanline**, or `PhysicalMaterial` for Arnold and other renderers.

---

## Legacy `.windows_model` & `.rigid_model` Building Support (Empire / Napoleon / Shogun 2)

- **`.windows_model` Full Roundtrip (`v1–v5`, vanilla `v4/v5`)**: Parses and writes the exact binary layout (`u32 part_count`, `u32`-length-prefixed UTF-16LE part names such as `windowa01_mat_0` and `doora01_mat_0`, `0x12345678` ARM object bodies with no bone index, and a 24-byte overall AABB footer). Part names are preserved both on scene nodes and in `MeshSettings` metadata so edited window/door meshes re-export under their exact engine names.
- **On-Disk ARGB Vertex Colour Mapping**: `.rigid_model`, `.animatable_rigid_model`, `.rigid_model_animation`, and `.windows_model` store per-vertex float4 colours on disk in **ARGB** `[A, R, G, B]` order (verified across painted Napoleon boulders, buildings, and destruction animations). The 3ds Max importers convert ARGB -> RGBA into map channel `0` (Vertex Color RGB) and channel `-2` (Vertex Alpha), and exporters convert RGBA -> ARGB back on save (defaulting unpainted scratch meshes to opaque white `(1, 1, 1, 1)` rather than black).
- **Napoleon Building Texture Resolution**: Viewport material previews automatically search sibling `../aaa_textures/` (and `<Texture Root>/buildings/aaa_textures/`) with case-insensitive DDS stem matching so bare texture names like `Eastern_European_farmhouse_windows_diffuse` resolve cleanly.

---

## Shogun 2 Grass Shader (`.rigid_model_v2`, `material_type = 3`, `v0–v3`)

- **Full Roundtrip (`v0–v3`)**: Supports importing, editing, and exporting Total War: Shogun 2 ground-clutter grass meshes (`grass_low`, `grass_med`, `grass_hi`, `forest_low`, `forest_med`, `forest_hi`, `mud`, `sand`, or custom grass assets) with Material ID `shogun2_grass (3)` and Vertex Format `S2_GRASS` (`Shogun2_Grass`).
- **28-Byte Binary Vertex Layout**: Preserves `half4` vertex positions (`w = 1.0`), full `float32` UV0 (`TEXCOORD0`), BGRA-swizzled lighting normals (`NORMAL0`), BGRA-swizzled per-triangle card face normals (`NORMAL1`, recomputed automatically in game space on export), and BGRA-swizzled vertex colours (`COLOR0`, with RGB albedo tint defaulting to white `(1, 1, 1)` on unpainted scratch meshes and **Vertex Alpha** channel `-2` controlling wind sway + specular intensity).
- **Double-Sided Back-to-Back Cards**: Preserves unshared per-triangle corners (`index[k] == k`) and duplicate back-to-back winding required by Shogun 2's `CULL_BACK` grass shader.
- **Seasonal Texture Stem Preview**: Resolves Shogun 2 grass base texture stems (such as `battleterrain/vegetation/climate/japan_deciduous/grass/grass`) to seasonal diffuse maps (`_su_diffuse`, `_sp_diffuse`, `_au_diffuse`, `_wi_diffuse`) in either **Texture Root Dir** or the imported `.rigid_model_v2` directory, with alpha cutout transparency enabled in viewport previews (and without loading `grass_normal.dds`).

---

## Shogun 2 Vegetation & Trees (`.rigid_model_v2`, `.tree_mesh`, `.collision`, `v0–v2`)

- **All Vegetation Materials & Binary Layouts (`v0–v2`)**:
  - **Tree Branches & Leaf Canopies (`v1/v2`)**: Material IDs `shogun2_tree_branch (43)` and `shogun2_tree_leaf (44)` with 60-byte `S2_TREE_V3` vertices (`pos0`, `pos1`, `normal`, `tangent`, `bitangent`, `uv`, `weights_and_bone`, `colour`—all IEEE 754 `float16` with no BGRA swizzling).
  - **Legacy `.tree_mesh`, Shrubs & Burned Decals (`v0/v1`)**: Material IDs `shogun2_tree_branch_legacy (19)`, `shogun2_tree_leaf_legacy (20)`, and `shogun2_tree_decal (7)` with 52-byte `S2_TREE_LEGACY` vertices.
  - **Tree Billboards (`v1/v2`)**: Material ID `shogun2_tree_billboard (8)` with 28-byte `S2_TREE_BILLBOARD` vertices and genuinely indexed multi-triangle silhouette cutouts (`vertex_count < index_count`).
- **`M0`/`M1` Bind-Pose Reconstruction & Pivot Editing**: Reconstructs model-space positions on import via `(M0 * pos0) * w0 + (M1 * pos1) * w1` (handling full-weight leaf canopies in `pos1` and blended lower-trunk vertices), lets you inspect and edit Bone 1 `M1` pivot XYZ (metres) in the **Mesh & Textures** tab, and encodes `pos1` inversely on export.
- **Wind Sway & Back-to-Back Leaf Cards**: Uses 3ds Max **Vertex Alpha** channel `-2` (`colour.a`: quadratic `a^2` horizontal sway plus vertical bobbing above `0.7`) and preserves unshared per-triangle corners (`index[k] == k`) so duplicate back-to-back `CULL_BACK` leaf cards keep their opposing winding and outward spherical vertex normals intact.
- **Seasonal Diffuse + Normal Viewport Previews**: Resolves the single binary texture stem to seasonal diffuse (`_su/_sp/_au/_wi_diffuse`) and normal (`_su/_sp/_au/_wi_normal` or `_normal`) maps on branches (opaque), leaves, and decals (alpha cutout), while tree billboards use diffuse-only alpha cutout previews with no normal map.
- **Companion `.rigid_model_v2.collision` (`CLSN` v1, 48B)**: Automatically imports companion `.rigid_model_v2.collision` trunk cylinder center/radius and tree AABB into the **Model & LODs** tab and writes an updated `.collision` file with recomputed union AABB on `.rigid_model_v2` export (skipped automatically for `.tree_mesh` exports).

---

## Total War: Attila / Rome II Vegetation & Battle Grass (`.rigid_model_v2`, `*_tech.cs2.parsed`, `v5–v6`)

- **All Four Attila Vegetation & Grass Material Types**:
  - **Tree Trunks & Branches (`mat 74 — tree`)** and **Canopy Leaves & Shrubs (`mat 75 — tree_leaf`)**: RMV2 `v6`, declared vertex format `6` (`VEGETATION`, 60-byte stride: float16 `pos0`, `pos1`, `normal`, `tangent`, `binormal`, `uv0`, `weights_and_bone` `[w0, w1, b0, b1]`, and `colour` `[R, G, B, sway_alpha]`), `shader = "default_dry"`, default `skeleton_name = "tree"`. Reconstructs bind-pose positions via `(M0 * pos0) * w0 + (M1 * pos1) * w1` (automatically inferring and propagating the species Bone 1 fall-pivot offset from blended trunk vertices to sibling leaf submeshes so canopies align accurately with `_tech.cs2.parsed`).
  - **Distant Tree Billboards (`mat 89 — tree_billboard_material`)**: RMV2 `v6`, declared vertex format `7` (`POSITION_UV`, 12-byte stride: float16 `pos` + `uv0`), `shader = "default"`, 4-vertex/2-triangle quad spanning `x ∈ [-R, +R]`, `y ∈ [0, H]`, `z = 0` with `u ∈ [0, 0.25]` and `*_billboard_diffuse.dds`. Use **Generate Billboard (89)** in the **Model & LODs** tab to build or refresh a vanilla-spec billboard quad automatically from your 3D LODs' bounding cylinder.
  - **Battle Grass (`mat 69 — grass`, `v5` & `v6`)**: Declared vertex format `5` (`GRASS`, 28-byte stride: half4 `pos`, float2 `uv0`, BGRA-swizzled lighting `normal`, geometric `face_normal`, and `colour` with wind-sway alpha), unshared per-triangle corners (`index[k] == k`), and automatic game-space `face_normal` recomputation on export.
- **Per-Instance Tint Palette & Bone 1 Offset UI**: In the **Mesh & Textures** tab on RMV2 `v5`/`v6` assets, use **Quick Preset** (`Tree Bark (74)`, `Tree Leaf / Shrub (75)`, `Tree Billboard (89)`, `Battle Grass (69)`), edit the **3 Instance Tint Colours** (`vec4_params` indices `1, 2, 3`) via swatches or RGB spinboxes, and inspect/adjust the **Bone 1 Offset XYZ (m)**.
- **Companion `*_tech.cs2.parsed` (Collision Hull & Fire VFX Emitters)**:
  - On import of RMV2 `v5`/`v6` models, companion `<stem>_tech.cs2.parsed` files are auto-detected and their fire/smoke VFX emitter transforms are stored on the Model Root. Enable **Import `_tech.cs2.parsed` Fire VFX helpers** in the import dialog (or click **Spawn / Edit Fire VFX** in **Model & LODs**) to move or edit emitter `Point` helpers directly in the 3ds Max viewport, or click **Auto-Gen 2 Emitters** for scratch trees.
  - On export (when **Write companion `_tech.cs2.parsed`** is checked and enabled on the Model Root), the exporter rebuilds `<stem>_tech.cs2.parsed` directly from the lowest 3D LOD's triangles (excluding `mat 89` billboards), writing all 81-byte face/edge records and per-emitter face groups from live `TechVFX` helpers (or stored emitters / auto-generated defaults).
- **`tree_metadata.txt` Helper & Clean Viewport Previews**: Automatically looks up `battleterrain/vegetation/trees/tree_metadata.txt` on import to populate `CollX/Y/Z`, `CollHeight`, `CollRadius`, and `Burnable` in **Model & LODs** with a **Copy Row** button for TSV export. Viewport previews enable alpha cutout on `tree_leaf (75)`, `tree_billboard_material (89)`, and `grass (69)`, keep `tree (74)` opaque, skip dummy placeholder slots (`test_gray`, `test_gloss_map`, `test_black`, `flatnormal`), and resolve seasonal diffuse fallbacks (`_su/_sp/_au/_wi_diffuse`) and sibling `../textures/<species>/` folders.

---

## Import Workflow, Persistent Dialogs, Helpers & Multi-File Import

- **Persistent Import Settings**: All import dialogs (`RMV2`, `Anim`, `ARM`/`RIGID`, `WINDOWS`, `VMPF`, `VWM`, `RMA`) automatically remember their last-used checkbox, dropdown, scale, directory, and texture root options across close/reopen and 3ds Max restarts via `QSettings`.
- **Disable Helper Hierarchy Objects**: Uncheck **Create Helper hierarchy objects (Root / LOD Dummies)** on any mesh import dialog (`RMV2`, `ARM`/`RIGID`, `WINDOWS`, `VMPF`, `VWM`, `RMA`) to skip creating Dummy helpers and per-LOD layers—meshes/polys are imported directly onto the **currently active layer** (with coarser LOD nodes hidden instead of layers).
- **Combine LOD Subobjects (`_lod0X` + Shared Multi/Sub-Object Material)**: When Helper creation is disabled in the `RMV2`, `ARM`/`RIGID`, `WINDOWS`, `VMPF`, `VWM`, or `RMA` importers, enable **Combine LOD subobjects into one mesh/poly per LOD** to merge each LOD's subobjects into a single `Editable_Mesh` or `Editable_Poly` named `<SourceFileStem>_lod01`, `<SourceFileStem>_lod02`, ... (1-based) with consistent 1-based **Material IDs**. When material creation is enabled, LODs within the same object or building destruction level whose sub-materials match on exact material ID, vertex format, shader, alpha mode, render/texture flags, and texture paths share a single **Multi/Sub-Object** (`Multimaterial`) (or standalone material when only one unique sub-material exists) with remapped Material IDs; LODs with distinct mesh/vertex types or disjoint materials (such as tree billboard LODs or baked LOD atlases) still receive their own unique materials.
- **Building Piece Letter Naming & Multi/Sub-Object Materials (`RMV2` / `RMV1` / `ARM` / `RMA`)**: When multiple building subobjects share a piece and destruction level within the same LOD (e.g. `_piece01_destruct01_lod01_0`, `_piece01_destruct01_lod01_1`, ... or multiple `piece01_destruct01` submeshes in a single LOD), each piece is automatically renamed with an alphabetic suffix (`piece01a`, `piece01b`, `piece01c`, ...), assigned consistent 1-based face **Material IDs**, and linked to a shared **Multi/Sub-Object** material—including across companion `_lodNN` files of the same building destruction level whenever material & vertex types match, even when **Combine LOD subobjects** is disabled.
- **Multi-File Import Across Formats**: Select multiple files at once (separated by `;` or multi-selected in Browse) in `RMV2`, `ARM`/`RIGID`, `WINDOWS`, `VMPF`, `VWM`, or `RMA` import dialogs to import every model onto its own separate layer (nesting per-LOD sub-layers underneath when Helper hierarchy creation is enabled).

---

## Requirements

- **Autodesk 3ds Max 2025 or 2026** (ships with Python 3.11 and PySide6 6.5.3).
- **NumPy** (`>=1.26,<2`, compatible with PySide6 / shiboken6 6.5.3 ABI).

If NumPy is not yet installed inside 3ds Max's embedded Python interpreter, install it once from an elevated Command Prompt / PowerShell:

```powershell
"C:\Program Files\Autodesk\3ds Max 2026\Python\3dsmaxpy.exe" -m pip install "numpy>=1.26,<2"
```

---

## Building and Installing the AppBundle

### 1. Build the `.bundle` and `.zip` package

From the repository root:

```bash
python tools/build_max_bundle.py
```

This generates:
- `dist/TotalWarRMV2.bundle/` — ready-to-install 3ds Max Application Plugin bundle
- `dist/TotalWarRMV2-3dsMax2026.zip` — distributable archive containing `TotalWarRMV2.bundle/`

### 2. Install into 3ds Max 2026

Copy `dist/TotalWarRMV2.bundle` into one of Autodesk's auto-loaded plugin folders:

- Per-user install: `%APPDATA%\Autodesk\ApplicationPlugins\TotalWarRMV2.bundle`
- Machine-wide install: `%PROGRAMDATA%\Autodesk\ApplicationPlugins\TotalWarRMV2.bundle`

Restart 3ds Max 2026.

---

## Usage in 3ds Max 2026

### Menu & MacroScripts

On startup, `Contents/Post-Start-Up_Scripts/TotalWarRMV2_Startup.ms` registers a **Total War** menu on the 3ds Max main menu bar (right before **Help** via `#cuiRegisterMenus`) containing:

- **Total War Tool Panel** (`TW_OpenPanel`) — opens/focuses the dockable PySide6 panel (`TotalWarRMV2Dock`)
- **Import / Export / Batch Export `.rigid_model_v2...`** (`TW_ImportRMV2`, `TW_ExportRMV2`, `TW_BatchExportRMV2`)
- **Import / Export `.anim...`** (`TW_ImportAnim`, `TW_ExportAnim`)
- **Pre-Rome 2 (Shogun 2 / Napoleon / Empire)** submenu:
  - **Import / Export ARM / Rigid Model...** (`TW_ImportARM`, `TW_ExportARM`)
  - **Import / Export `.windows_model...`** (`TW_ImportWindowsModel`, `TW_ExportWindowsModel`)
  - **Import / Export `.variant_part_mesh...`** (`TW_ImportVMPF`, `TW_ExportVMPF`)
  - **Import / Export `.variant_weighted_mesh...`** (`TW_ImportVWM`, `TW_ExportVWM`)
  - **Import / Export `.rigid_model_animation...`** (`TW_ImportRMA`, `TW_ExportRMA`)

All 16 MacroScripts carry hover tooltips and are exposed under **Customize -> Customize User Interface** in the **`Total War`** category.

### Tool Panel Tabs (with Hover Tooltips Everywhere)

1. **Import / Export**: Live **Scene Units** readout, launch buttons for modern RMV2/Anim and Pre-Rome 2 formats, batch export, and operation log.
2. **Model & LODs**: Select **Container Format** (`RMV2`, `ARM`, `RIGID`, `WINDOWS`, `VMPF`, `VWM`) and format version; capability-driven fields adapt automatically (Root Material Names for VMPF v3, Root Shader Parameters for VMPF/VWM, Skeleton Name, Attachment Points, and interactive LOD table).
3. **Mesh & Textures**: Capability-driven mesh metadata (`vertex_format`, `material_id`, `alpha_mode`, `render_flag`, `shader_name`, `texture_directory`, `filters`, `matrix_index`, VMPF part material names, ARM v4+ / Windows Model / VWM attachment shader parameters), **Copy Settings to Selected**, texture slots editor, and viewport preview material builder (`Standard (Legacy)` when Scanline is active, `PhysicalMaterial` on Arnold/other renderers).
4. **Skeleton & Settings**: Edit `.anim` skeleton metadata (`anim_version` `v0–v8`, `header_type`, `anim_fps`, `flags`, preserved `events` summary), configure persisted **Auto-convert Units**, **Texture Root Directory**, and **Default Scale** via `QSettings`, and verify runtime dependencies.
