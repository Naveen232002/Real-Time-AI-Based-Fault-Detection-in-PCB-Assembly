# Program the weights of the tile-map network into the external flash of the NUCLEO-N657X0-Q.
#
# Only the weights are written: firmware\Model\NUCLEO-N657X0-Q-TileMap\network_data.hex, to
# 0x70380000 and above. The boot loader and application that the board starts from flash
# (0x70000000 .. 0x7037FFFF) are not touched. Needed once per compiled network; the application
# itself is loaded into RAM with tilemap_build_run.ps1 -Run.
#
# The board must be in development boot mode (JP2 / BOOT1 on 2-3) with the ST-LINK connected.
#
# Usage: .\tilemap_flash_weights.ps1 [-NoVerify]
param(
    [switch]$NoVerify,
    [string]$Programmer = 'C:\Naveen\Programs\Cube Programmer\bin\STM32_Programmer_CLI.exe'
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$weights = Join-Path $root 'firmware\Model\NUCLEO-N657X0-Q-TileMap\network_data.hex'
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

# After the external loader has used the flash, the flash controller of an application that is
# loaded without a power cycle gets no answer. The application recovers from that by itself (it
# restarts the board through Standby mode once, see Flash_Recover in main.c), and
# tools\board_run.py then loads it a second time. Unplugging the board for a moment does the same.
& $Programmer -c port=SWD mode=HWRSTPULSE ap=1 2>&1 | Out-Null
'weights programmed'
