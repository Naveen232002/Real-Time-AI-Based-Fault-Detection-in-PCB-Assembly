# Quick look at a checkpoint while the training is still running: export and quantise the newest weights,
# choose thresholds on part of the val views and draw the boxes on the camera pictures of the earlier board check.
#
# Usage: .\look.ps1 [-Run v8n_384] [-Weights last] [-Name components_look]
param(
    [string]$Run = 'v8n_384',
    [string]$Weights = 'last',
    [string]$Name = 'components_look',
    [int]$Limit = 200
)

$ErrorActionPreference = 'Continue'
$python = Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'
$pictures = Join-Path $PSScriptRoot '..\bringup\tilemap\verify\board_1\view_*.png'
Set-Location $PSScriptRoot

& $python export_quantize.py --run $Run --weights $Weights --samples 100 --name $Name 2>&1 |
    ForEach-Object { "$_" } | Where-Object { $_ -match '^INT8|^    (box|cls|image)' }
& $python evaluate.py --model "onnx\${Name}_int8.onnx" --limit $Limit --choose-thresholds --tag $Name 2>&1 |
    ForEach-Object { "$_" } | Where-Object { $_ -match 'average precision|thresholds chosen|^val s|parts found|boxes: right|^    (Resistor|Capacitor|IC|Connector) ' }
& $python evaluate.py --model "onnx\${Name}_int8.onnx" --pictures $pictures --sheet "results\${Name}_camera.jpg" --columns 5 2>&1 |
    ForEach-Object { "$_" } | Where-Object { $_ -match 'boxes|saved' }
