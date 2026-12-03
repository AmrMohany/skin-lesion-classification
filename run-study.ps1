param(
    [int]$Epochs = 12,
    [int]$Batch = 16,
    [int]$Size = 224,
    [string]$Python = 'python',
    [string]$RunDir = 'runs/main',
    [switch]$TrainOnly
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

function Invoke-Python {
    & $Python @args
    if ($LASTEXITCODE -ne 0) { throw "Python exited with code $LASTEXITCODE." }
}

$variants = 'baseline', 'weighted', 'photometric', 'combined'
$seeds = 17, 29, 43
if ($Epochs -lt 1 -or $Batch -lt 1) { throw 'Epochs and Batch must be positive.' }
New-Item -ItemType Directory -Path $RunDir -Force | Out-Null
$configPath = Join-Path $RunDir 'study-config.json'
$config = [ordered]@{
    epochs = $Epochs
    batch = $Batch
    size = $Size
    variants = $variants
    seeds = $seeds
    train = (Get-FileHash -LiteralPath 'data/manifests/train.csv').Hash
    val = (Get-FileHash -LiteralPath 'data/manifests/val.csv').Hash
} | ConvertTo-Json -Compress
if (Test-Path -LiteralPath $configPath) {
    if ((Get-Content -LiteralPath $configPath -Raw).Trim() -cne $config) {
        throw 'This run uses different training settings or data. Specify a new RunDir.'
    }
} else {
    Set-Content -LiteralPath $configPath -Value $config -Encoding UTF8
}

foreach ($variant in $variants) {
    foreach ($seed in $seeds) {
        $trial = Join-Path $RunDir "$variant-$seed"
        $checkpoint = Join-Path $trial 'best.pt'
        if ((Test-Path -LiteralPath $checkpoint) -and
            (Test-Path -LiteralPath (Join-Path $trial 'training.csv'))) {
            continue
        }
        if (Test-Path -LiteralPath (Join-Path $RunDir 'comparison.csv')) {
            throw 'A completed study cannot be retrained in place. Use a new RunDir.'
        }
        Invoke-Python experiment.py train --variant $variant --seed $seed --epochs $Epochs --batch $Batch --size $Size --out $trial
    }
}

if ($TrainOnly) { return }

foreach ($variant in $variants) {
    foreach ($seed in $seeds) {
        $trial = Join-Path $RunDir "$variant-$seed"
        $checkpoint = Join-Path $trial 'best.pt'
        foreach ($split in 'internal', 'external') {
            Invoke-Python experiment.py evaluate --checkpoint $checkpoint --split $split --batch $Batch --out (Join-Path $trial $split)
        }
    }
}
Invoke-Python compare.py $RunDir
