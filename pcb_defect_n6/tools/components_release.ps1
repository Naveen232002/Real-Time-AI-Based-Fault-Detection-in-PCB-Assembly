# Build the tile-map + component-box application, sign it for the boot ROM and collect in
# pcb_defect_n6\release_components the files that make the board start it by itself from flash.
#
# Usage: .\components_release.ps1 [-Clean]
#
# Nothing is written to the board here; release_components\flash_board.ps1 does that.
# The tile-map-only release (tilemap_release.ps1, release_tilemap\) is not touched.
param(
    [switch]$Clean,
    [string]$GccBin = 'C:\Naveen\Programs\ST\STM32CubeIDE_1.14.1\STM32CubeIDE\plugins\com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.14.3.rel1.win32_1.0.100.202602081740\tools\bin',
    [string]$CubeProgrammerBin = 'C:\Naveen\Programs\Cube Programmer\bin'
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$firmware = Join-Path $root 'firmware'
$build = Join-Path $firmware 'Application\NUCLEO-N657X0-Q-Parts\build\app\obj'
$tilemapModel = Join-Path $firmware 'Model\NUCLEO-N657X0-Q-TileMap'
$componentsModel = Join-Path $firmware 'Model\NUCLEO-N657X0-Q-Components'
$release = Join-Path $root 'release_components'
$env:PATH = "$GccBin;$CubeProgrammerBin;$env:PATH"

if ($Clean) {
    & (Join-Path $PSScriptRoot 'components_build_run.ps1') -Clean
}
else {
    & (Join-Path $PSScriptRoot 'components_build_run.ps1')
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

# Lowest RAM address that ST Edge AI gave to a network (pools of size 0 are not used)
function Get-LowestPool([string]$networkSource) {
    $lowest = [uint32]::MaxValue
    foreach ($line in (Get-Content $networkSource -TotalCount 200)) {
        if ($line -match 'name=\w+ offset=(0x34[0-9A-Fa-f]+)\s+absolute_mode size=(\d+)') {
            $start = [Convert]::ToUInt32($Matches[1], 16)
            if ([uint64]$Matches[2] -gt 0 -and $start -lt $lowest) {
                $lowest = $start
            }
        }
    }
    if ($lowest -eq [uint32]::MaxValue) {
        throw "no activation pool found in $networkSource"
    }
    return $lowest
}

function Get-Define([string]$header, [string]$name) {
    $line = Get-Content $header | Where-Object { $_ -match "#define $name\s+(\S+)" } | Select-Object -First 1
    if (-not $line) {
        throw "$name not found in $header"
    }
    $null = $line -match "#define $name\s+(\S+)"
    return $Matches[1].TrimEnd('U', 'L')
}

$poolStart = [Math]::Min((Get-LowestPool (Join-Path $tilemapModel 'network.c')), (Get-LowestPool (Join-Path $componentsModel 'components.c')))
$stackTop = Get-Symbol '_estack'
$stackLimit = Get-Symbol '_sstack'
$dataEnd = Get-Symbol 'end'
$signedSize = (Get-Item $signed).Length

$applicationSlot = [uint32]0x70100000
$tilemapWeights = [Convert]::ToUInt32((Get-Define (Join-Path $tilemapModel 'tilemap_weights.h') 'TILEMAP_WEIGHTS_ADDRESS'), 16)
$tilemapBytes = [uint32](Get-Define (Join-Path $tilemapModel 'tilemap_weights.h') 'TILEMAP_WEIGHTS_BYTES')
$componentWeights = [Convert]::ToUInt32((Get-Define (Join-Path $componentsModel 'components_weights.h') 'COMPONENTS_WEIGHTS_ADDRESS'), 16)
$componentBytes = [uint32](Get-Define (Join-Path $componentsModel 'components_weights.h') 'COMPONENTS_WEIGHTS_BYTES')

# The boot ROM puts the boot loader (FSBL\ai_fsbl.hex, linked for 0x34180400) at 0x34180000. The boot
# loader then copies the application image, header first, to 0x34000000: the image has to end below
# the boot loader itself.
$imageStart = [uint32]0x34000000
$bootLoaderStart = [uint32]0x34180000

'application RAM   0x34000400 .. 0x{0:X8} (data ends at 0x{1:X8}, {2:N0} KB free below the stack)' -f $stackTop, $dataEnd, (($stackLimit - $dataEnd) / 1024)
'network RAM       0x{0:X8} .. 0x34300000' -f $poolStart
'image in RAM      0x{0:X8} .. 0x{1:X8} while the boot loader at 0x{2:X8} copies it' -f $imageStart, ($imageStart + $signedSize), $bootLoaderStart
'flash: application 0x{0:X8} + {1:N0} KB, tile-map weights 0x{2:X8} + {3:N2} MB, component weights 0x{4:X8} + {5:N2} MB' -f `
    $applicationSlot, ($signedSize / 1024), $tilemapWeights, ($tilemapBytes / 1MB), $componentWeights, ($componentBytes / 1MB)

if ($stackTop -gt $poolStart) {
    throw 'the application RAM overlaps the memory of the networks: align STM32N657xx_tilemap_components.ld with the .mpool files'
}
if ($dataEnd -ge $stackLimit) {
    throw 'the application data reaches into the stack'
}
if (($imageStart + $signedSize) -gt $bootLoaderStart) {
    throw 'the application image is too large: the boot loader would overwrite itself while copying it'
}
if (($applicationSlot + $signedSize) -gt $tilemapWeights) {
    throw 'the application image reaches into the tile-map weights'
}
if (($tilemapWeights + $tilemapBytes) -gt $componentWeights) {
    throw 'the tile-map weights reach into the component weights'
}
if ((Get-Item (Join-Path $tilemapModel 'network_data.bin')).Length -ne $tilemapBytes) {
    throw 'network_data.bin does not have the size given in tilemap_weights.h'
}
if ((Get-Item (Join-Path $componentsModel 'components_data.bin')).Length -ne $componentBytes) {
    throw 'components_data.bin does not have the size given in components_weights.h'
}

# --- release folder ------------------------------------------------------------------------------
New-Item -ItemType Directory -Force $release | Out-Null
Copy-Item (Join-Path $firmware 'FSBL\ai_fsbl.hex') (Join-Path $release '1_ai_fsbl.hex') -Force
Copy-Item $signed (Join-Path $release '2_application_sign.bin') -Force
Copy-Item (Join-Path $tilemapModel 'network_data.hex') (Join-Path $release '3_tilemap_weights.hex') -Force
Copy-Item (Join-Path $componentsModel 'components_data.hex') (Join-Path $release '4_component_weights.hex') -Force
Get-ChildItem $release | Select-Object Length, LastWriteTime, FullName | Format-Table -AutoSize -Wrap
