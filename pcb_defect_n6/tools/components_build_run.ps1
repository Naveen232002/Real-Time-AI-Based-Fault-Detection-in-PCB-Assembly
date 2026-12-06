# Build the tile-map + component-box application and, optionally, load it into the RAM of the board
# and show its console (development boot mode, nothing is written to the flash).
#
# This is the second project: firmware\Application\NUCLEO-N657X0-Q-Parts. The tile-map-only
# application (tilemap_build_run.ps1) and what the board starts from flash are not touched.
#
# Usage: .\components_build_run.ps1 [-Clean] [-Run] [-Seconds 12] [-Log file]
#
#   -Run   load build\app\obj\Project.elf with tools\board_run.py and listen to the console
param(
    [switch]$Clean,
    [switch]$Run,
    [double]$Seconds = 12,
    [string]$Log = '',
    [string]$GccBin = 'C:\Naveen\Programs\ST\STM32CubeIDE_1.14.1\STM32CubeIDE\plugins\com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.14.3.rel1.win32_1.0.100.202602081740\tools\bin',
    [string]$MakeBin = 'C:\win64devkit\w64devkit\bin'
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$application = Join-Path $root 'firmware\Application\NUCLEO-N657X0-Q-Parts'
$elf = Join-Path $application 'build\app\obj\Project.elf'
$env:PATH = "$GccBin;$MakeBin;$env:PATH"

Push-Location $application
try {
    $ErrorActionPreference = 'Continue'  # compiler warnings arrive on the error stream
    if ($Clean) {
        & make clean 2>&1 | Out-Null
    }
    $buildLog = & make -j12 2>&1
    $makeExit = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    $buildLog | Out-File (Join-Path $application 'build.log') -Encoding utf8
    if ($makeExit -ne 0) {
        $buildLog | Where-Object { "$_" -match 'error|Error|undefined' } | Select-Object -First 30
        throw "make failed with exit code $makeExit, full log in $application\build.log"
    }
    $buildLog | Where-Object { "$_" -match '(Src|Inc)[/\\].*warning' } | Select-Object -First 20
    $buildLog | Where-Object { "$_" -match 'Memory region|RAM:|NPURAM_APP:' }
}
finally {
    Pop-Location
}

if ($Run) {
    $python = Join-Path $root '.venv\Scripts\python.exe'
    $arguments = @((Join-Path $PSScriptRoot 'board_run.py'), $elf, '--seconds', $Seconds)
    if ($Log) {
        $arguments += @('--log', $Log)
    }
    & $python @arguments
}
