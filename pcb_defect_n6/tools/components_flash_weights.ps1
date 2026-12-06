# Program the weights of the component detector into the external flash of the NUCLEO-N657X0-Q.
#
# Only these weights are written: firmware\Model\NUCLEO-N657X0-Q-Components\components_data.hex, to
# 0x70600000 and above. Everything below stays as it is: the boot loader and the application the
# board starts from flash (0x70000000 .. 0x7037FFFF) and the weights of the tile map (0x70380000 ..
# 0x704FDFFF). Needed once per compiled component network; the application itself is loaded into
# RAM with components_build_run.ps1 -Run.
#
# The board must be in development boot mode (JP2 / BOOT1 on 2-3) with the ST-LINK connected.
#
# Usage: .\components_flash_weights.ps1 [-NoVerify]
param(
    [switch]$NoVerify,
    [string]$Programmer = 'C:\Naveen\Programs\Cube Programmer\bin\STM32_Programmer_CLI.exe'
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$weights = Join-Path $root 'firmware\Model\NUCLEO-N657X0-Q-Components\components_data.hex'
$loader = Join-Path (Split-Path $Programmer) 'ExternalLoader\MX25UM51245G_STM32N6570-NUCLEO.stldr'
foreach ($file in $Programmer, $loader, $weights) {
    if (-not (Test-Path $file)) {
        throw "not found: $file"
    }
}

$arguments = @('-c', 'port=SWD', 'mode=UR', '-el', $loader, '-w', $weights)
if (-not $NoVerify) {
    $arguments += '-v'
}
$output = & $Programmer @arguments 2>&1
$programmerExit = $LASTEXITCODE
$output | Where-Object { "$_" -match 'Size  |Address  |Erasing external|File download complete|verified|Error|error' } |
    ForEach-Object { "$_".Trim() }
if ($programmerExit -ne 0) {
    throw "programming failed (exit code $programmerExit). Is JP2 on 2-3 and the ST-LINK connected?"
}

# As after tilemap_flash_weights.ps1: the application loaded next restarts the board once through
# Standby mode to get the flash controller back, and tools\board_run.py loads it a second time.
& $Programmer -c port=SWD mode=HWRSTPULSE ap=1 2>&1 | Out-Null
'component weights programmed'
