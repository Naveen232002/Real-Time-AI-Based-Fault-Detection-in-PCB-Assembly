# Train the two network variants one after the other on the GPU; progress goes to runs\<name>\train.log.
#
# Usage: .\train_all.ps1 [-Epochs 80] [-Runs p4,fpn] [-Suffix _e160]
param(
    [int]$Epochs = 80,
    [string[]]$Runs = @('p4', 'fpn'),
    [int]$Size = 384,
    [string]$Suffix = ''
)

$python = Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'
Set-Location $PSScriptRoot
foreach ($architecture in $Runs) {
    $name = "${architecture}_${Size}${Suffix}"
    $runDir = Join-Path $PSScriptRoot "runs\$name"
    New-Item -ItemType Directory -Force -Path $runDir | Out-Null
    & $python -u train.py --name $name --arch $architecture --size $Size --epochs $Epochs --workers 8 *> (Join-Path $runDir 'train.log')
}
