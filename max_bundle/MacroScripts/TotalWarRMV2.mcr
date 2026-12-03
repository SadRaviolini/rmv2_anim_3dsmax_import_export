-- Total War RMV2 & Anim Tools MacroScripts for Autodesk 3ds Max 2026

macroScript TW_OpenPanel
    category:"Total War"
    buttonText:"Total War Tool Panel"
    toolTip:"Open / Focus the Total War RMV2 & Anim Tool Panel"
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
    toolTip:"Import a Total War .rigid_model_v2 (v5-v8) model"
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
    toolTip:"Export scene hierarchy or selection to a Total War .rigid_model_v2 file"
(
    on execute do
    (
        if (TotalWarRMV2_EnsurePythonPath != undefined) do TotalWarRMV2_EnsurePythonPath()
        python.execute "import max_rmv2.startup as _tw_s; _tw_s.run_export_rmv2()"
    )
)

macroScript TW_ImportAnim
    category:"Total War"
    buttonText:"Import .anim..."
    toolTip:"Import a Total War .anim (v4-v8) skeleton or animation clip"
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
    toolTip:"Export selected skeleton or animation clip to a Total War .anim file"
(
    on execute do
    (
        if (TotalWarRMV2_EnsurePythonPath != undefined) do TotalWarRMV2_EnsurePythonPath()
        python.execute "import max_rmv2.startup as _tw_s; _tw_s.run_export_anim()"
    )
)
