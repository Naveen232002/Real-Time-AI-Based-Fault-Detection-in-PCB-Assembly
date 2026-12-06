# Quantise the model with the given options, compile it with ST Edge AI and measure the accuracy of
# the graph ST Edge AI compiled (st_ai_output/*_OE_*.onnx, fed like the camera feeds the board).
# That graph, not the quantised model handed to the tool, is what the Neural-ART executes.
#
# Usage: .\try_quantisation.ps1 -Tag name -QuantArgs '--method','percentile','--float-tail' [-Split test] [-Size 256]
param(
    [Parameter(Mandatory = $true)][string]$Tag,
    [Parameter(Mandatory = $true)][string[]]$QuantArgs,
    [string]$Split = 'test',
    [int]$Size = 256,
    [string]$Python = 'C:\Naveen\Programs\Python\python.exe'
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$quantised = Join-Path $root "onnx\pcb_yolo26m_${Size}_qdq_$Tag.onnx"

# Messages that the Python tools write to the error stream are not failures
$ErrorActionPreference = 'Continue'
$log = & $Python (Join-Path $PSScriptRoot 'quantize_qdq.py') $Size @QuantArgs --tag $Tag 2>&1
if (-not (Test-Path $quantised)) {
    $log | Select-Object -Last 12
    throw "quantisation failed for $Tag"
}

$compile = & (Join-Path $PSScriptRoot 'compile_trial.ps1') -Model $quantised -Tag "q_$Tag" -Profile pcb -OutputType float32
$compile | Where-Object { $_ -match 'exit code|activations \(rw\)|unallocated' }
$compiled = Get-ChildItem (Join-Path $root "firmware\Model\trials\q_$Tag\st_ai_output") -Filter '*_OE_*.onnx' | Select-Object -First 1
if (-not $compiled) {
    throw "ST Edge AI did not compile $Tag"
}

foreach ($model in $quantised, $compiled.FullName) {
    & $Python (Join-Path $PSScriptRoot 'eval_onnx.py') $model --split $Split 2>&1 | Where-Object { $_ -match '^RESULT' }
}
