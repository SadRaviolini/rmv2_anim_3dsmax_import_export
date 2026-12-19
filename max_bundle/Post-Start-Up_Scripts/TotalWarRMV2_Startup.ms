-- Total War RMV2, Pre-Rome 2 & Anim Post-Start-Up script for Autodesk 3ds Max 2025 / 2026

global TotalWarRMV2_PythonDir = undefined

(
    local thisScript = getSourceFileName()
    local scriptsDir = pathConfig.removePathLeaf thisScript
    local contentsDir = pathConfig.removePathLeaf scriptsDir
    TotalWarRMV2_PythonDir = pathConfig.appendPath contentsDir "Python"
)

global TotalWarRMV2_EnsurePythonPath
fn TotalWarRMV2_EnsurePythonPath =
(
    if (TotalWarRMV2_PythonDir != undefined) do
    (
        local normPath = substituteString TotalWarRMV2_PythonDir "\\" "/"
        local cmd = "import sys\np = r'" + normPath + "'\nif p not in sys.path:\n    sys.path.insert(0, p)\n"
        python.execute cmd
    )
)

TotalWarRMV2_EnsurePythonPath()

global TotalWarRMV2_RegisterMenus
fn TotalWarRMV2_RegisterMenus =
(
    local menuMgr = callbacks.notificationParam()
    if menuMgr != undefined do
    (
        local mainMenuBar = menuMgr.mainMenuBar
        if mainMenuBar != undefined do
        (
            -- Standard Help Menu GUID in 3ds Max 2025/2026 CUI menu system
            local helpMenuId = "cee8f758-2199-411b-81e7-d3ff4a80d143"
            local totalWarMenuId = "9B7E3E21-4B6D-4D62-9F5B-2A8E34D50100"
            local legacyMenuId = "9B7E3E21-4B6D-4D62-9F5B-2A8E34D50110"

            local twMenu = mainMenuBar.CreateSubMenu totalWarMenuId "Total War" beforeId:helpMenuId
            if twMenu != undefined do
            (
                -- 647394 is the built-in MacroScript Action Table ID
                twMenu.CreateAction "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3001" 647394 "TW_OpenPanel`Total War"
                twMenu.CreateSeparator "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3002"
                twMenu.CreateAction "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3003" 647394 "TW_ImportRMV2`Total War"
                twMenu.CreateAction "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3004" 647394 "TW_ExportRMV2`Total War"
                twMenu.CreateAction "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3008" 647394 "TW_BatchExportRMV2`Total War"
                twMenu.CreateSeparator "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3005"
                twMenu.CreateAction "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3006" 647394 "TW_ImportAnim`Total War"
                twMenu.CreateAction "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3007" 647394 "TW_ExportAnim`Total War"
                twMenu.CreateSeparator "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3009"

                local preRome2Menu = twMenu.CreateSubMenu legacyMenuId "Pre-Rome 2 (Shogun 2 / Napoleon / Empire)"
                if preRome2Menu != undefined do
                (
                    preRome2Menu.CreateAction "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3010" 647394 "TW_ImportARM`Total War"
                    preRome2Menu.CreateAction "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3011" 647394 "TW_ExportARM`Total War"
                    preRome2Menu.CreateSeparator "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3012"
                    preRome2Menu.CreateAction "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3013" 647394 "TW_ImportVMPF`Total War"
                    preRome2Menu.CreateAction "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3014" 647394 "TW_ExportVMPF`Total War"
                    preRome2Menu.CreateSeparator "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3015"
                    preRome2Menu.CreateAction "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3016" 647394 "TW_ImportVWM`Total War"
                    preRome2Menu.CreateAction "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3017" 647394 "TW_ExportVWM`Total War"
                    preRome2Menu.CreateSeparator "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3018"
                    preRome2Menu.CreateAction "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3019" 647394 "TW_ImportRMA`Total War"
                    preRome2Menu.CreateAction "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3020" 647394 "TW_ExportRMA`Total War"
                    preRome2Menu.CreateSeparator "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3021"
                    preRome2Menu.CreateAction "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3022" 647394 "TW_ImportWindowsModel`Total War"
                    preRome2Menu.CreateAction "8F3F0F4E-9A5C-4D31-8A4B-1C0F291A3023" 647394 "TW_ExportWindowsModel`Total War"
                )
            )
        )
    )
)

callbacks.removeScripts id:#totalWarRMV2Menu
callbacks.addScript #cuiRegisterMenus TotalWarRMV2_RegisterMenus id:#totalWarRMV2Menu
