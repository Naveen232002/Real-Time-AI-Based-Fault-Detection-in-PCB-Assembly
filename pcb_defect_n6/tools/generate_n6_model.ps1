# Compile the quantised PCB defect model for the STM32N6 Neural-ART and install the result in the
# firmware tree (same steps as ST's Model/generate-n6-model_NUCLEO-N657X0-Q.sh, with this project's
# memory pool profile and a float32 output because the box decoding is kept in float).
#
# Usage: .\generate_n6_model.ps1 [-Model <quantised .onnx>] [-Profile pcb]
param(
    [string]$Model = (Join-Path $PSScriptRoot '..\onnx\pcb_yolo26m_256_int8.onnx'),
    [string]$Profile = 'pcb',
    [string]$StEdgeAi = 'C:\Naveen\Programs\ST Edge AI Core\4.0\Utilities\windows\stedgeai.exe',
    [string]$GccBin = 'C:\Naveen\Programs\ST\STM32CubeIDE_1.14.1\STM32CubeIDE\plugins\com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.14.3.rel1.win32_1.0.100.202602081740\tools\bin'
)

$ErrorActionPreference = 'Stop'
$weightsAddress = '0x70380000'  # must match the octoFlash pool of the .mpool file

$Model = (Resolve-Path $Model).Path
$modelDir = (Resolve-Path (Join-Path $PSScriptRoot '..\firmware\Model')).Path
$boardDir = Join-Path $modelDir 'NUCLEO-N657X0-Q'
$output = Join-Path $modelDir 'st_ai_output'
$workspace = Join-Path $modelDir 'st_ai_ws'

Push-Location $modelDir
try {
    & $StEdgeAi generate --model $Model --target stm32n6 `
        --st-neural-art "$Profile@user_neuralart_NUCLEO-N657X0-Q.json" `
        --input-data-type uint8 --output-data-type float32 `
        --inputs-ch-position chlast --outputs-ch-position chfirst `
        --output $output --workspace $workspace 2>&1 |
        Tee-Object -FilePath (Join-Path $modelDir 'stedgeai_generate.log') |
        Where-Object { $_ -match 'input 1/1|output 1/1|weights \(ro\)|activations \(rw\)|npuRAM|octoFlash|Total number of epochs|>> |unallocated|rror' } |
        Where-Object { $_ -notmatch 'Compiler arguments' }
    if ($LASTEXITCODE -ne 0) {
        throw "stedgeai failed with exit code $LASTEXITCODE; see $modelDir\stedgeai_generate.log"
    }
}
finally {
    Pop-Location
}

foreach ($name in 'network.c', 'network_ecblobs.h', 'stai_network.c', 'stai_network.h') {
    Copy-Item (Join-Path $output $name) (Join-Path $boardDir $name) -Force
}
$weightsBin = Join-Path $boardDir 'network_data.xSPI2.bin'
$weightsHex = Join-Path $boardDir 'network_data.hex'
Copy-Item (Join-Path $output 'network_atonbuf.xSPI2.raw') $weightsBin -Force
& (Join-Path $GccBin 'arm-none-eabi-objcopy.exe') -I binary $weightsBin --change-addresses $weightsAddress -O ihex $weightsHex
if ($LASTEXITCODE -ne 0) {
    throw 'objcopy failed'
}

Write-Output '--- installed in the firmware tree ---'
Get-ChildItem $boardDir | Select-Object Length, Name | Format-Table -AutoSize
