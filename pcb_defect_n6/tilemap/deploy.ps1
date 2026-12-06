# From a trained run to the files of the firmware, in one go:
#
#   1. export the network to ONNX and quantise it to int8          (export_quantize.py)
#   2. compile it for the Neural-ART and install it in firmware\Model\NUCLEO-N657X0-Q-TileMap
#                                                                   (build_for_n6.py)
#   3. measure the compiled graph on the PC, choose the class thresholds and write
#      tilemap_thresholds.h into the same folder                    (evaluate.py --compiled --install)
#
# Afterwards: tools\tilemap_flash_weights.ps1 (weights into the flash) and
#             tools\tilemap_build_run.ps1 -Run (build the application, load it, show the console).
#
# Usage: .\deploy.ps1 -Run fpn_384_e160 [-Description "text shown in the start-up banner"] [-Beta 1.0]
#
#   -Beta   F-beta score used to choose the thresholds: 1 balances missed defects and false alarms,
#           0.5 gives fewer false alarms, 2 fewer missed defects
param(
    [Parameter(Mandatory = $true)][string]$Run,
    [string]$Description = '',
    [double]$Beta = 1.0
)

$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'
Set-Location $PSScriptRoot
if (-not $Description) {
    $Description = "tile map, YOLOv8n backbone, 384x384 int8 (run $Run)"
}

function Invoke-Step([string]$title, [string[]]$arguments) {
    Write-Output "=== $title"
    $ErrorActionPreference = 'Continue'  # the tools write progress to the error stream
    & $python @arguments 2>&1 | ForEach-Object { "$_" } |
        Where-Object { $_ -notmatch 'onnxruntime|^\s*$|Collecting tensor|Finding optimal|Number of tensors|Number of histogram|Percentile :' }
    $exitCode = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($exitCode -ne 0) {
        throw "$title failed (exit code $exitCode)"
    }
}

Invoke-Step 'export and quantise' @('export_quantize.py', '--run', $Run)
Invoke-Step 'compile for the NPU' @('build_for_n6.py', '--model', "onnx\pcb_tilemap_${Run}_int8.onnx")
Invoke-Step 'measure and choose thresholds' @(
    'evaluate.py', '--compiled', '--install', '--save-logits', '--name', $Description, '--beta', "$Beta"
)
