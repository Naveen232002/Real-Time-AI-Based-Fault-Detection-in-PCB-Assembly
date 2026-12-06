# Build the FreeRTOS tile-map application, sign it for the boot ROM and collect in
# pcb_defect_n6\release_tilemap the files that make the board start it by itself from flash.
#
# Usage: .\tilemap_release.ps1 [-Clean]
#
# Nothing is written to the board here; release_tilemap\flash_board.ps1 does that.
param(
    [switch]$Clean,
    [string]$GccBin = 'C:\Naveen\Programs\ST\STM32CubeIDE_1.14.1\STM32CubeIDE\plugins\com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.14.3.rel1.win32_1.0.100.202602081740\tools\bin',
    [string]$CubeProgrammerBin = 'C:\Naveen\Programs\Cube Programmer\bin'
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$firmware = Join-Path $root 'firmware'
$build = Join-Path $firmware 'Application\NUCLEO-N657X0-Q-TileMap\build\app\obj'
$modelDir = Join-Path $firmware 'Model\NUCLEO-N657X0-Q-TileMap'
$release = Join-Path $root 'release_tilemap'
$env:PATH = "$GccBin;$CubeProgrammerBin;$env:PATH"

if ($Clean) {
    & (Join-Path $PSScriptRoot 'tilemap_build_run.ps1') -Clean
}
else {
    & (Join-Path $PSScriptRoot 'tilemap_build_run.ps1')
}

# --- sign (header for the boot ROM; --align is required from STM32CubeProgrammer v2.21 on) ---------
$signed = Join-Path $build 'Project_sign.bin'
Remove-Item $signed -ErrorAction SilentlyContinue
& STM32_SigningTool_CLI -s -bin (Join-Path $build 'Project.bin') -nk -t ssbl -hv 2.3 --align -o $signed | Out-Null
if (-not (Test-Path $signed)) {
    throw 'STM32_SigningTool_CLI did not produce Project_sign.bin'
}

# --- memory map check ----------------------------------------------------------------------------
function Get-Symbol([string]$name) {
    $line = & arm-none-eabi-nm (Join-Path $build 'Project.elf') | Where-Object { $_ -match " $name$" } | Select-Object -First 1
    if (-not $line) {
        throw "symbol $name not found"
    }
    return [Convert]::ToUInt32(($line -split ' ')[0], 16)
}

$networkSource = Get-Content (Join-Path $modelDir 'network.c') -TotalCount 200
$poolLine = $networkSource | Where-Object { $_ -match 'name=npuRAM3 offset=(0x[0-9A-Fa-f]+)' } | Select-Object -First 1
if (-not $poolLine) {
    throw 'activation pool not found in network.c'
}
$null = $poolLine -match 'name=npuRAM3 offset=(0x[0-9A-Fa-f]+)'
$poolStart = [Convert]::ToUInt32($Matches[1], 16)
$stackTop = Get-Symbol '_estack'
$stackLimit = Get-Symbol '_sstack'
$dataEnd = Get-Symbol 'end'
$weightsStart = [uint32]0x70380000
$weightsSize = (Get-Item (Join-Path $modelDir 'network_data.bin')).Length
$applicationSlot = [uint32]0x70100000

'application RAM   0x34000400 .. 0x{0:X8} (data ends at 0x{1:X8}, {2:N0} KB free below the stack)' -f $stackTop, $dataEnd, (($stackLimit - $dataEnd) / 1024)
'network RAM       0x{0:X8} .. 0x34300000' -f $poolStart
'flash: application 0x{0:X8} + {1:N0} KB, weights 0x{2:X8} + {3:N2} MB' -f $applicationSlot, ((Get-Item $signed).Length / 1024), $weightsStart, ($weightsSize / 1MB)

if ($stackTop -gt $poolStart) {
    throw 'the application RAM overlaps the network activation pool: align STM32N657xx_tilemap.ld with the .mpool file'
}
if ($dataEnd -ge $stackLimit) {
    throw 'the application data reaches into the stack'
}
if (($applicationSlot + (Get-Item $signed).Length) -gt $weightsStart) {
    throw 'the application image reaches into the weights'
}

# --- release folder ------------------------------------------------------------------------------
New-Item -ItemType Directory -Force $release | Out-Null
Copy-Item (Join-Path $firmware 'FSBL\ai_fsbl.hex') (Join-Path $release '1_ai_fsbl.hex') -Force
Copy-Item $signed (Join-Path $release '2_application_sign.bin') -Force
Copy-Item (Join-Path $modelDir 'network_data.hex') (Join-Path $release '3_network_weights.hex') -Force
Get-ChildItem $release | Select-Object Length, LastWriteTime, FullName | Format-Table -AutoSize -Wrap
