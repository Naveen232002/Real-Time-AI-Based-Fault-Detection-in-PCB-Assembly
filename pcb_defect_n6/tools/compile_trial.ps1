# Compile a quantised ONNX model for the STM32N6 Neural-ART with the NUCLEO-N657X0-Q memory layout
# and report whether it fits. Results go to a scratch folder next to the firmware's Model folder.
#
# Usage: .\compile_trial.ps1 -Model <path to .onnx> [-Tag name] [-Profile default] [-OutputType int8|float32]
#                            [-OutputLayout chfirst|chlast]
param(
    [Parameter(Mandatory = $true)][string]$Model,
    [string]$Tag = 'trial',
    [string]$Profile = 'default',
    [string]$OutputType = 'int8',
    [string]$OutputLayout = 'chfirst',
    [string]$NeuralArtJson = 'user_neuralart_NUCLEO-N657X0-Q.json'
)

$ErrorActionPreference = 'Stop'
$stedgeai = 'C:\Naveen\Programs\ST Edge AI Core\4.0\Utilities\windows\stedgeai.exe'
$modelDir = 'C:\Naveen\Projects\PCB Defect Detection\STM32N6 Full Resolution\pcb_defect_n6\firmware\Model'
$output = Join-Path $modelDir "trials\$Tag\st_ai_output"
$workspace = Join-Path $modelDir "trials\$Tag\st_ai_ws"

Push-Location $modelDir
try {
    $log = & $stedgeai generate --model $Model --target stm32n6 `
        --st-neural-art "$Profile@$NeuralArtJson" `
        --input-data-type uint8 --output-data-type $OutputType `
        --inputs-ch-position chlast --outputs-ch-position $OutputLayout `
        --output $output --workspace $workspace 2>&1
    $exitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}

$text = ($log | Out-String) -replace "`r", ''
$lines = $text -split "`n" | Where-Object { $_ -notmatch '^\s*PASS:' -and $_.Trim() -ne '' }
Write-Output "exit code: $exitCode"
$lines |
    Where-Object { $_ -notmatch 'atonn\.exe' } |
    Where-Object { $_ -match "Can't find any memory pool|unallocated|Error|error|Warning|used|Total|total|epochs|Epoch|weights|activations|ROM|RAM" } |
    Select-Object -First 60
if (Test-Path (Join-Path $output 'network.c')) {
    Write-Output '--- generated files ---'
    Get-ChildItem $output | Select-Object Name, Length | Format-Table -AutoSize
}
