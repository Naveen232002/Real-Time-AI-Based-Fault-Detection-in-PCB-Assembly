# Thresholds for two settings of the F-beta score on the val views, to choose between "find more parts"
# (beta 1) and "draw fewer wrong boxes" (beta 0.5). Writes results\<name>_val_beta*.json and a log each.
#
# Usage: .\compare_betas.ps1 -Name components_v8n_384
param(
    [Parameter(Mandatory = $true)][string]$Name
)

$ErrorActionPreference = 'Continue'
$python = Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'
Set-Location $PSScriptRoot
foreach ($beta in '1.0', '0.5') {
    $tag = "${Name}_val_beta$($beta -replace '\.', '')"
    & $python evaluate.py --model "onnx\${Name}_int8.onnx" --choose-thresholds --beta $beta --tag $tag 2>&1 |
        ForEach-Object { "$_" } | Out-File "results\$tag.log" -Encoding utf8
}
'DONE'
