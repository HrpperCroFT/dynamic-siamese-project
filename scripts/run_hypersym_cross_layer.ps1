param(
    [string]$Seeds = '1',
    [string[]]$Levels = @('l4', 'l3', 'l2', 'l1'),
    [string[]]$GeneratorLevels = $Levels,
    [int[]]$Epochs = @(5),
    [switch]$Classification
)

$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $python = '..\..\.venv\Scripts\python.exe'
    $method = 'hyper-sym'
    if ($Classification) { $method = 'hyper-sym-classification' }
    $baseArgs = @(
        '--data-root', '..\..\data',
        '--datasets', 'cub,cars,dogs,flowers,nabirds,aircraft',
        '--seeds', $Seeds, '--K-list', '10', '--M-per-class', '10',
        '--eval-classes', '50', '--min-target-images-per-class', '25',
        '--n-kernels', '2', '--out-ch', '16',
        '--checkpoint-dir', 'runs/loocv_resnet18_k5_k10',
        '--base-split-manifest', 'results/loocv_resnet18_k10_classification_25plus.csv.manifest.json',
        '--methods', $method
    )
    $seedTag = $Seeds.Replace(',', '-')
    foreach ($epoch in $Epochs) {
        foreach ($application in $Levels) {
            foreach ($generator in $GeneratorLevels) {
                $epochTag = if ($epoch -eq 5) { '' } else { "_epochs$epoch" }
                $output = "results/hypersym_cross_layer_k10_seed${seedTag}_${method}_${generator}_to_${application}${epochTag}.csv"
                $resumeArgs = @()
                if (Test-Path -LiteralPath $output) { $resumeArgs = @('--resume') }
                & $python -u scripts/run_resnet18_comparison.py @baseArgs @resumeArgs --feature-level $application --generator-level $generator --adapt-epochs $epoch --output $output
                if ($LASTEXITCODE -ne 0) {
                    throw "Hyper-Sym failed for generator $generator, application $application, epochs $epoch"
                }
                & $python scripts/analysis/summarize_resnet18_comparison.py $output
                if ($LASTEXITCODE -ne 0) { throw "Could not summarize $output" }
            }
        }
    }
} finally {
    Pop-Location
}
