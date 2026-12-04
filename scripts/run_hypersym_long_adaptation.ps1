$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $python = '..\..\.venv\Scripts\python.exe'
    $runArgs = @(
        '--data-root', '..\..\data',
        '--datasets', 'cub,cars,dogs,flowers,nabirds,aircraft',
        '--seeds', '1,2,3,4,5', '--K-list', '10', '--M-per-class', '10',
        '--eval-classes', '50', '--min-target-images-per-class', '25',
        '--n-kernels', '2', '--out-ch', '16', '--eval-at-epochs', '20,25,30',
        '--log-support-bce', '--generator-level', 'l4',
        '--checkpoint-dir', 'runs/loocv_resnet18_k5_k10',
        '--base-split-manifest', 'results/loocv_resnet18_k10_classification_25plus.csv.manifest.json',
        '--methods', 'hyper-sym-classification'
    )
    $variants = [ordered]@{ l4 = 'none'; l3 = 'stride2' }
    foreach ($layer in $variants.Keys) {
        $output = "results/hypersym_long_adaptation_k10_l4_to_$layer.csv"
        $resumeArgs = @()
        if (Test-Path -LiteralPath $output) { $resumeArgs = @('--resume') }
        & $python -u scripts/run_resnet18_comparison.py @runArgs @resumeArgs --feature-level $layer --hyper-head-downsample $variants[$layer] --output $output
        if ($LASTEXITCODE -ne 0) { throw "Long adaptation failed for $layer" }
        & $python scripts/analysis/summarize_resnet18_comparison.py $output
        if ($LASTEXITCODE -ne 0) { throw "Could not summarize $output" }
    }
} finally {
    Pop-Location
}
