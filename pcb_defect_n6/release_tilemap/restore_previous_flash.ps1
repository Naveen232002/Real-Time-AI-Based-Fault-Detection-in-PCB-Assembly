# Put back what was in the flash of the NUCLEO-N657X0-Q before the tile-map detector was programmed
# (the ST example: boot loader at 0x70000000 and its application at 0x70100400).
#
# The copy was read from the board right before flash_board.ps1 ran:
#   backup_before_standalone\flash_0x70000000_3500KB.bin   0x70000000 .. 0x7037FFFF
# The network weights of the detector at 0x70380000 and above are not touched.
#
# Before running: jumper JP2 (BOOT1) on 2-3 (development boot), ST-LINK connected.
# Afterwards: JP2 back to 1-2, unplug and replug the board.
#
# Usage: .\restore_previous_flash.ps1 [-DryRun]
param(
    [switch]$DryRun,
    [string]$Programmer = 'C:\Naveen\Programs\Cube Programmer\bin\STM32_Programmer_CLI.exe'
)

$ErrorActionPreference = 'Stop'
$loader = Join-Path (Split-Path $Programmer) 'ExternalLoader\MX25UM51245G_STM32N6570-NUCLEO.stldr'
$backup = Join-Path $PSScriptRoot 'backup_before_standalone\flash_0x70000000_3500KB.bin'
foreach ($file in $Programmer, $loader, $backup) {
    if (-not (Test-Path $file)) {
        throw "not found: $file"
    }
}

$arguments = @('-c', 'port=SWD', 'mode=UR', '-el', $loader, '-w', $backup, '0x70000000', '-v')
if ($DryRun) {
    Write-Host "`"$Programmer`" $($arguments -join ' ')"
    return
}
& $Programmer @arguments
if ($LASTEXITCODE -ne 0) {
    throw "programming failed (exit code $LASTEXITCODE). Is JP2 on 2-3 and the ST-LINK connected?"
}
Write-Host "`nDone. Move JP2 (BOOT1) back to 1-2, unplug and replug the board." -ForegroundColor Green
