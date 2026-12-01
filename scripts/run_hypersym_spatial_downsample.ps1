param(
    [string[]]$Modes = @('stride2', 'learned', 'none'),
    [string]$OutputPrefix = 'hypersym_spatial_downsample_k10_l3',
    [ValidateRange(1, 1000)]
    [int[]]$Epochs = @(10),
    [switch]$LogSupportBce
)

$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $python = '..\..\.venv\Scripts\python.exe'
    $experimentArgs = @(
        '--data-root', '..\..\data',
        '--datasets', 'cub,cars,dogs,flowers,nabirds,aircraft',
        '--seeds', '1,2,3,4,5', '--K-list', '10', '--M-per-class', '10',
        '--eval-classes', '50', '--min-target-images-per-class', '25',
        '--n-kernels', '2', '--out-ch', '16',
        '--generator-level', 'l4', '--feature-level', 'l3',
        '--checkpoint-dir', 'runs/loocv_resnet18_k5_k10',
        '--base-split-manifest', 'results/loocv_resnet18_k10_classification_25plus.csv.manifest.json',
        '--methods', 'hyper-sym-classification'
    )
    if ($LogSupportBce) { $experimentArgs += '--log-support-bce' }
    foreach ($epoch in $Epochs) {
        foreach ($mode in $Modes) {
            $epochTag = if ($epoch -eq 10 -and -not $LogSupportBce) { '' } else { "_epochs$epoch" }
            $output = "results/${OutputPrefix}_${mode}${epochTag}.csv"
            $resumeArgs = @()
            if (Test-Path -LiteralPath $output) { $resumeArgs = @('--resume') }
            & $python -u scripts/run_resnet18_comparison.py @experimentArgs @resumeArgs --adapt-epochs $epoch --hyper-head-downsample $mode --output $output
            if ($LASTEXITCODE -ne 0) { throw "Hyper-Sym failed for mode $mode at $epoch epochs" }
            & $python scripts/analysis/summarize_resnet18_comparison.py $output
            if ($LASTEXITCODE -ne 0) { throw "Could not summarize $output" }
        }
    }
} finally {
    Pop-Location
}
