# Build the NUCLEO-N657X0-Q application with the PCB defect model, sign it for the boot ROM, check
# that application and network do not overlap in memory, and collect the four files to program in
# pcb_defect_n6\release.
#
# Usage: .\build_firmware.ps1 [-Clean]
param(
    [switch]$Clean,
    [string]$GccBin = 'C:\Naveen\Programs\ST\STM32CubeIDE_1.14.1\STM32CubeIDE\plugins\com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.14.3.rel1.win32_1.0.100.202602081740\tools\bin',
    [string]$MakeBin = 'C:\win64devkit\w64devkit\bin',
    [string]$CubeProgrammerBin = 'C:\Naveen\Programs\Cube Programmer\bin'
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$firmware = Join-Path $root 'firmware'
$application = Join-Path $firmware 'Application\NUCLEO-N657X0-Q'
$build = Join-Path $application 'build\Application\NUCLEO-N657X0-Q'
$modelDir = Join-Path $firmware 'Model\NUCLEO-N657X0-Q'
$release = Join-Path $root 'release'
$env:PATH = "$GccBin;$MakeBin;$CubeProgrammerBin;$env:PATH"

# --- build ---------------------------------------------------------------------------------------
Push-Location $application
try {
    $ErrorActionPreference = 'Continue'  # compiler warnings arrive on the error stream
    if ($Clean) {
        & make clean | Out-Null
    }
    $log = & make -j8 2>&1
    $makeExit = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    $log | Out-File (Join-Path $application 'build.log') -Encoding utf8
    if ($makeExit -ne 0) {
        $log | Select-Object -Last 30
        throw "make failed with exit code $makeExit, full log in $application\build.log"
    }
    $log | Where-Object { "$_" -match 'Memory region|AXISRAM1_S|FLASH:' }
}
finally {
    Pop-Location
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

$networkSource = Get-Content (Join-Path $modelDir 'network.c') -TotalCount 120
$poolLine = $networkSource | Where-Object { $_ -match 'name=npuRAM3 offset=(0x[0-9A-Fa-f]+)' } | Select-Object -First 1
if (-not $poolLine) {
    throw 'activation pool not found in network.c'
}
$null = $poolLine -match 'name=npuRAM3 offset=(0x[0-9A-Fa-f]+)'
$poolStart = [Convert]::ToUInt32($Matches[1], 16)
$stackTop = Get-Symbol '_estack'
$stackLimit = Get-Symbol '_sstack'
$dataEnd = Get-Symbol 'end'

$sections = & arm-none-eabi-readelf -S -W (Join-Path $build 'Project.elf')
$flashLine = $sections | Where-Object { $_ -match '\.flash_section\s+PROGBITS\s+([0-9a-f]+)\s+[0-9a-f]+\s+([0-9a-f]+)' } | Select-Object -First 1
$null = $flashLine -match '\.flash_section\s+PROGBITS\s+([0-9a-f]+)\s+[0-9a-f]+\s+([0-9a-f]+)'
$blobStart = [Convert]::ToUInt32($Matches[1], 16)
$blobSize = [Convert]::ToUInt32($Matches[2], 16)
$weightsStart = [uint32]0x70380000
$weightsSize = (Get-Item (Join-Path $modelDir 'network_data.xSPI2.bin')).Length
$applicationSlot = [uint32]0x70100000

'application RAM   0x34000400 .. 0x{0:X8} (data ends at 0x{1:X8}, {2:N0} KB free below the stack)' -f $stackTop, $dataEnd, (($stackLimit - $dataEnd) / 1024)
'network RAM       0x{0:X8} .. 0x343C0000' -f $poolStart
'flash: application 0x{0:X8} + {1:N0} KB, weights 0x{2:X8} + {3:N1} MB, blobs 0x{4:X8} + {5:N0} KB' -f `
    $applicationSlot, ((Get-Item $signed).Length / 1024), $weightsStart, ($weightsSize / 1MB), $blobStart, ($blobSize / 1024)

if ($stackTop -gt $poolStart) {
    throw 'the application RAM overlaps the network activation pool: align STM32N657xx.ld with the .mpool file'
}
if ($dataEnd -ge $stackLimit) {
    throw 'the application data reaches into the stack'
}
if (($applicationSlot + (Get-Item $signed).Length) -gt $weightsStart) {
    throw 'the application image reaches into the weights'
}
if (($weightsStart + $weightsSize) -gt $blobStart) {
    throw 'the weights reach into the epoch-controller blobs: move the FLASH region of STM32N657xx.ld'
}

# --- release folder ------------------------------------------------------------------------------
New-Item -ItemType Directory -Force $release | Out-Null
Copy-Item (Join-Path $firmware 'FSBL\ai_fsbl.hex') (Join-Path $release '1_ai_fsbl.hex') -Force
Copy-Item $signed (Join-Path $release '2_application_sign.bin') -Force
# The blob file is cut out of the ELF, which adds a "start address" record that belongs to the
# application in RAM; it has no meaning for a flash data file and is left out.
Get-Content (Join-Path $build 'Project_ecblobs.hex') |
    Where-Object { $_ -notmatch '^:04000005' } |
    Set-Content (Join-Path $release '3_network_ecblobs.hex') -Encoding Ascii
Copy-Item (Join-Path $modelDir 'network_data.hex') (Join-Path $release '4_network_weights.hex') -Force
Get-ChildItem $release | Select-Object Length, LastWriteTime, FullName | Format-Table -AutoSize -Wrap
