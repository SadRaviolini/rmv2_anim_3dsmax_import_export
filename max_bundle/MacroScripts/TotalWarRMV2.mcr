-- Total War RMV2, Pre-Rome 2 & Anim Tools MacroScripts for Autodesk 3ds Max 2026

macroScript TW_OpenPanel
    category:"Total War"
    buttonText:"Total War Tool Panel"
    toolTip:"Open / Focus the Total War RMV2, Pre-Rome 2 & Anim Tool Panel"
(
    on execute do
    (
        if (TotalWarRMV2_EnsurePythonPath != undefined) do TotalWarRMV2_EnsurePythonPath()
        python.execute "import max_rmv2.startup as _tw_s; _tw_s.open_tool_panel()"
    )
)

macroScript TW_ImportRMV2
    category:"Total War"
    buttonText:"Import .rigid_model_v2..."
    toolTip:"Import a Total War .rigid_model_v2 (v1-v3 Shogun 2, or v5-v8 Rome II through Warhammer III)"
(
    on execute do
    (
        if (TotalWarRMV2_EnsurePythonPath != undefined) do TotalWarRMV2_EnsurePythonPath()
        python.execute "import max_rmv2.startup as _tw_s; _tw_s.run_import_rmv2()"
    )
)

macroScript TW_ExportRMV2
    category:"Total War"
    buttonText:"Export .rigid_model_v2..."
    toolTip:"Export scene hierarchy or selection to a Total War .rigid_model_v2 (v1-v3, v5-v8) file"
(
    on execute do
    (
        if (TotalWarRMV2_EnsurePythonPath != undefined) do TotalWarRMV2_EnsurePythonPath()
        python.execute "import max_rmv2.startup as _tw_s; _tw_s.run_export_rmv2()"
    )
)

macroScript TW_BatchExportRMV2
    category:"Total War"
    buttonText:"Batch Export All RMV2 Roots..."
    toolTip:"Export every RMV2 Root helper in the scene to individual .rigid_model_v2 files"
(
    on execute do
    (
        if (TotalWarRMV2_EnsurePythonPath != undefined) do TotalWarRMV2_EnsurePythonPath()
        python.execute "import max_rmv2.startup as _tw_s; _tw_s.run_batch_export_rmv2()"
    )
)

macroScript TW_ImportAnim
    category:"Total War"
    buttonText:"Import .anim..."
    toolTip:"Import a Total War .anim (v0-v1 Shogun 2/Empire/Napoleon or v4-v8) skeleton or animation clip"
(
    on execute do
    (
        if (TotalWarRMV2_EnsurePythonPath != undefined) do TotalWarRMV2_EnsurePythonPath()
        python.execute "import max_rmv2.startup as _tw_s; _tw_s.run_import_anim()"
    )
)

macroScript TW_ExportAnim
    category:"Total War"
    buttonText:"Export .anim..."
    toolTip:"Export selected skeleton bind pose or timeline animation clip to a Total War .anim (v0-v1, v4-v8) file"
(
    on execute do
    (
        if (TotalWarRMV2_EnsurePythonPath != undefined) do TotalWarRMV2_EnsurePythonPath()
        python.execute "import max_rmv2.startup as _tw_s; _tw_s.run_export_anim()"
    )
)

macroScript TW_ImportARM
    category:"Total War"
    buttonText:"Import ARM / Rigid Model..."
    toolTip:"Import an Empire / Napoleon / Shogun 2 .animatable_rigid_model or .rigid_model (v0-v5)"
(
    on execute do
    (
        if (TotalWarRMV2_EnsurePythonPath != undefined) do TotalWarRMV2_EnsurePythonPath()
        python.execute "import max_rmv2.startup as _tw_s; _tw_s.run_import_arm()"
    )
)

macroScript TW_ExportARM
    category:"Total War"
    buttonText:"Export ARM / Rigid Model..."
    toolTip:"Export scene meshes to an Empire / Napoleon / Shogun 2 .animatable_rigid_model or .rigid_model (v0-v5)"
(
    on execute do
    (
        if (TotalWarRMV2_EnsurePythonPath != undefined) do TotalWarRMV2_EnsurePythonPath()
        python.execute "import max_rmv2.startup as _tw_s; _tw_s.run_export_arm()"
    )
)

macroScript TW_ImportVMPF
    category:"Total War"
    buttonText:"Import .variant_part_mesh..."
    toolTip:"Import a Shogun 2 .variant_part_mesh (v0, v2, v3) unit part (skinned or rigid library)"
(
    on execute do
    (
        if (TotalWarRMV2_EnsurePythonPath != undefined) do TotalWarRMV2_EnsurePythonPath()
        python.execute "import max_rmv2.startup as _tw_s; _tw_s.run_import_vmpf()"
    )
)

macroScript TW_ExportVMPF
    category:"Total War"
    buttonText:"Export .variant_part_mesh..."
    toolTip:"Export scene meshes to a Shogun 2 .variant_part_mesh (v0, v2, v3) file"
(
    on execute do
    (
        if (TotalWarRMV2_EnsurePythonPath != undefined) do TotalWarRMV2_EnsurePythonPath()
        python.execute "import max_rmv2.startup as _tw_s; _tw_s.run_export_vmpf()"
    )
)

macroScript TW_ImportVWM
    category:"Total War"
    buttonText:"Import .variant_weighted_mesh..."
    toolTip:"Import an Empire / Napoleon .variant_weighted_mesh (merging companion LODs and rigid attachments)"
(
    on execute do
    (
        if (TotalWarRMV2_EnsurePythonPath != undefined) do TotalWarRMV2_EnsurePythonPath()
        python.execute "import max_rmv2.startup as _tw_s; _tw_s.run_import_vwm()"
    )
)

macroScript TW_ExportVWM
    category:"Total War"
    buttonText:"Export .variant_weighted_mesh..."
    toolTip:"Export skinned unit parts and rigid attachments to an Empire / Napoleon .variant_weighted_mesh file"
(
    on execute do
    (
        if (TotalWarRMV2_EnsurePythonPath != undefined) do TotalWarRMV2_EnsurePythonPath()
        python.execute "import max_rmv2.startup as _tw_s; _tw_s.run_export_vwm()"
    )
)

macroScript TW_ImportRMA
    category:"Total War"
    buttonText:"Import .rigid_model_animation..."
    toolTip:"Import an Empire / Napoleon / Shogun 2 .rigid_model_animation (ARM + embedded headerless .anim)"
(
    on execute do
    (
        if (TotalWarRMV2_EnsurePythonPath != undefined) do TotalWarRMV2_EnsurePythonPath()
        python.execute "import max_rmv2.startup as _tw_s; _tw_s.run_import_rma()"
    )
)

macroScript TW_ExportRMA
    category:"Total War"
    buttonText:"Export .rigid_model_animation..."
    toolTip:"Export bone-parented meshes and embedded headerless .anim to a .rigid_model_animation file"
(
    on execute do
    (
        if (TotalWarRMV2_EnsurePythonPath != undefined) do TotalWarRMV2_EnsurePythonPath()
        python.execute "import max_rmv2.startup as _tw_s; _tw_s.run_export_rma()"
    )
)

macroScript TW_ImportWindowsModel
    category:"Total War"
    buttonText:"Import .windows_model..."
    toolTip:"Import an Empire / Napoleon / Shogun 2 building .windows_model file (named window/door sub-objects)"
(
    on execute do
    (
        if (TotalWarRMV2_EnsurePythonPath != undefined) do TotalWarRMV2_EnsurePythonPath()
        python.execute "import max_rmv2.startup as _tw_s; _tw_s.run_import_windows_model()"
    )
)

macroScript TW_ExportWindowsModel
    category:"Total War"
    buttonText:"Export .windows_model..."
    toolTip:"Export named window/door building meshes to an Empire / Napoleon / Shogun 2 .windows_model file"
(
    on execute do
    (
        if (TotalWarRMV2_EnsurePythonPath != undefined) do TotalWarRMV2_EnsurePythonPath()
        python.execute "import max_rmv2.startup as _tw_s; _tw_s.run_export_windows_model()"
    )
)
