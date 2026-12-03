# Total War RMV2 & Anim Tools for Autodesk 3ds Max 2026

A Python / PySide6 / NumPy plugin for Autodesk **3ds Max 2025 / 2026** that imports and exports Total War `.rigid_model_v2` (versions 5–8) models and `.anim` (versions 4–8) skeletons and animation clips.

> **Scope (Phase 1)**  
> This release targets modern Total War `.rigid_model_v2` (v5–v8: Rome II, Attila, Thrones of Britannia, Three Kingdoms, Troy, Warhammer I–III, Pharaoh) and `.anim` (v4–v8). Legacy Shogun 2 / Empire / Napoleon formats will follow in Phase 2.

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

On startup, `Contents/Post-Start-Up_Scripts/TotalWarRMV2_Startup.ms` registers a **Total War** menu on the 3ds Max main menu bar (right before **Help** via `#cuiRegisterMenus`) with:

- **Total War Tool Panel** (`TW_OpenPanel`) — opens/focuses the dockable PySide6 panel (`TotalWarRMV2Dock`)
- **Import .rigid_model_v2...** (`TW_ImportRMV2`)
- **Export .rigid_model_v2...** (`TW_ExportRMV2`)
- **Import .anim...** (`TW_ImportAnim`)
- **Export .anim...** (`TW_ExportAnim`)

All five actions are also exposed under **Customize -> Customize User Interface** in the **`Total War`** category so you can bind hotkeys or toolbar buttons.

### Tool Panel Tabs

1. **Import / Export**: Quick launch buttons for RMV2/Anim import, export, batch export of all scene roots, and status/warning logs.
2. **Model & LODs**: Manage RMV2 Root Dummy helpers (version, skeleton name, attachment points) and LOD Dummy hierarchy (level, camera switch distances, quality levels, isolate best LOD).
3. **Mesh & Textures**: Edit per-mesh RMV2 metadata (`vertex_format`, `material_id`, `alpha_mode`, `shader_name`, `matrix_index`), inspect/edit pack texture slots, populate defaults, and rebuild viewport PBR previews (`PhysicalMaterial`).
4. **Skeleton & Settings**: Inspect/edit `.anim` skeleton metadata (`anim_version`, `anim_fps`, v7+ bone `flags`), configure persisted **Texture Root Directory** and **Default Scale** via `QSettings`, and verify Python runtime dependencies.

---

## Conventions & Workflows

- **Coordinate System**: Total War files use Y-up coordinates, whereas 3ds Max uses Z-up. Conversion between game space `(x, y, z)` and 3ds Max space `(-x, -z, y)` (plus UV V-flip and triangle winding reversal) happens automatically on import and export, leaving viewport orientation upright without baking root rotations onto your scene nodes.
- **Scene Hierarchy**:
  - **RMV2 Root (`Dummy`)** -> per-LOD **`Dummy`** helpers (each assigned to a matching 3ds Max Layer, with only LOD0 visible by default on multi-LOD imports) -> **`Editable_Mesh`** (or **`SplineShape`** for `MAT_ROPE` ropes) children.
  - **Skeleton (`Dummy`)** -> **Bone** hierarchy using `Linear_Position` and `Linear_Rotation` controllers for lossless key-per-frame round-tripping.
- **Metadata Preservation**: All Total War attributes (`MeshSettings`, `RootSettings`, `LodSettings`, `SkeletonSettings`, `BoneMetadata`, extra channel arrays, and pending bone weights prior to skeleton binding) are stored in UTF-8 JSON chunks on 3ds Max `AppData`.
- **Two-Order Import Workflow**:
  - *Skeleton first*: Import the skeleton `.anim` (bind-pose / `'building'`), select it (or any node inside the model root), then import `.rigid_model_v2` — meshes automatically bind via a `Skin` modifier (or reparent rigidly to their `matrix_index` bone).
  - *Model first*: Import `.rigid_model_v2` without a skeleton (weights are cached in node AppData slot 1), select the model root or meshes, then import the skeleton `.anim` — pending weights are promoted into live `Skin` modifiers (and `matrix_index` pieces attach rigidly) automatically.
- **Materials**: Viewport previews use `PhysicalMaterial` with `BitmapTexture` + `Normal_Bump` resolved from your configured **Texture Root Directory**. Exact pack-relative `.dds` paths remain in each mesh's `Texture Slots` metadata so exports are unaffected by preview setups.
