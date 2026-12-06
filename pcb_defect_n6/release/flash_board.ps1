# Program the NUCLEO-N657X0-Q external flash with the PCB defect detector.
#
# Before running:
#   1. Move jumper JP2 (BOOT1) to position 2-3: development boot. JP1 (BOOT0) stays on 1-2.
#   2. Connect the ST-LINK USB-C connector CN10 to this PC and press the reset button.
# After it has finished:
#   3. Move JP2 back to position 1-2 (boot from flash) and unplug/replug the board.
#   4. Connect the user USB-C connector CN8 to the PC: the board shows up as a webcam.
#
# Usage: .\flash_board.ps1              everything (first time, or after the model changed)
#        .\flash_board.ps1 -AppOnly     application and blobs only (after editing app_config.h)
#        .\flash_board.ps1 -DryRun      only print the programmer commands
param(
    [switch]$AppOnly,
    [switch]$NoVerify,
    [switch]$DryRun,
    [string]$Programmer = 'C:\Naveen\Programs\Cube Programmer\bin\STM32_Programmer_CLI.exe'
)

$ErrorActionPreference = 'Stop'
$loader = Join-Path (Split-Path $Programmer) 'ExternalLoader\MX25UM51245G_STM32N6570-NUCLEO.stldr'
foreach ($tool in $Programmer, $loader) {
    if (-not (Test-Path $tool)) {
        throw "not found: $tool (pass -Programmer <path to STM32_Programmer_CLI.exe>)"
    }
}

# File, address (empty for .hex files, which carry their addresses), what it is
$steps = @(
    @('1_ai_fsbl.hex', '', 'first stage boot loader'),
    @('2_application_sign.bin', '0x70100000', 'application'),
    @('3_network_ecblobs.hex', '', 'network epoch-controller blobs (0x72380000)'),
    @('4_network_weights.hex', '', 'network weights (0x70380000, about 19.5 MB, takes a few minutes)')
)
if ($AppOnly) {
    $steps = $steps[1..2]
}

foreach ($step in $steps) {
    $file = Join-Path $PSScriptRoot $step[0]
    if (-not (Test-Path $file)) {
        throw "not found: $file (run tools\build_firmware.ps1 first)"
    }
}

foreach ($step in $steps) {
    $file = Join-Path $PSScriptRoot $step[0]
    Write-Host "`n=== $($step[2]): $($step[0])" -ForegroundColor Cyan
    $arguments = @('-c', 'port=SWD', 'mode=HOTPLUG', '-el', $loader, '-hardRst', '-w', $file)
    if ($step[1]) {
        $arguments += $step[1]
    }
    if (-not $NoVerify) {
        $arguments += '-v'
    }
    if ($DryRun) {
        Write-Host "`"$Programmer`" $($arguments -join ' ')"
        continue
    }
    & $Programmer @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "programming $($step[0]) failed (exit code $LASTEXITCODE). Is JP2 on 2-3 and the board reset?"
    }
}

if (-not $DryRun) {
    Write-Host "`nDone. Move JP2 (BOOT1) back to 1-2, power-cycle the board and connect CN8 to the PC." -ForegroundColor Green
}
