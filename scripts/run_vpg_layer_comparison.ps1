param(
    [Parameter(Mandatory)]
    [ValidateSet('LOOCV', 'MetaOmnium', 'MetaAlbumMicro')]
    [string]$Benchmark,
    [switch]$TwoDomains
)

$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    if ($TwoDomains -and $Benchmark -ne 'MetaAlbumMicro') {
        throw '-TwoDomains applies to MetaAlbumMicro only'
    }
    $python = if (Test-Path .venv/Scripts/python.exe) { './.venv/Scripts/python.exe' }
              else { '../../.venv/Scripts/python.exe' }
    $data = if (Test-Path data/meta_omnium) { 'data' } else { '../../data' }
    $methods = 'vpg-resnet-l3,vpg-resnet-l4'
    if ($Benchmark -eq 'LOOCV') {
        $reference = 'results/loocv_resnet18_k10_classification_25plus.csv.manifest.json'
        $output = 'results/loocv_vpg_layers.csv'
        $runner = 'scripts/run_resnet18_comparison.py'
        $summary = 'scripts/analysis/summarize_resnet18_comparison.py'
        $runArgs = @(
            '--data-root', $data, '--datasets', 'cub,cars,dogs,flowers,nabirds,aircraft',
            '--seeds', '1,2,3,4,5', '--K-list', '10', '--M-per-class', '10',
            '--eval-classes', '50', '--min-target-images-per-class', '25',
            '--classification-metrics', '--methods', $methods, '--feature-level', 'l4',
            '--base-split-manifest', $reference, '--exact-base-split'
        )
    } else {
        if ($Benchmark -eq 'MetaOmnium') {
            $reference = 'results/meta_omnium_final.csv'
            $output = 'results/meta_omnium_vpg_layers.csv'
            $runner = 'scripts/run_meta_omnium.py'
            $root = Join-Path $data 'meta_omnium'
        } else {
            $reference = if ($TwoDomains) { 'results/meta_album_micro_support.csv' }
                         else { 'results/meta_album_micro_six_domains.csv' }
            $output = $reference.Replace('.csv', '_vpg_layers.csv')
            $runner = 'scripts/run_meta_album_micro.py'
            $root = Join-Path $data 'meta_album_micro'
        }
        $config = Get-Content -LiteralPath "$reference.config.json" -Raw | ConvertFrom-Json
        $targets = $config.target_roots.PSObject.Properties.Name
        $summary = 'scripts/analysis/summarize_benchmark_csv.py'
        $runArgs = @(
            '--data-root', $root, '--targets', ($targets -join ','), '--arches', $methods,
            '--seeds', ($config.seeds -join ','), '--shots', ($config.shots -join ','),
            '--way', "$($config.way)", '--queries-per-class', "$($config.queries_per_class)",
            '--episodes-per-seed', "$($config.episodes_per_seed)",
            '--target-image-cache', "$($config.target_image_cache)",
            '--episode-manifest', "$reference.episodes.json", '--require-existing-checkpoints'
        )
        foreach ($target in $targets) { $runArgs += @('--target', "$target=$target") }
    }
    if (Test-Path -LiteralPath $output) { $runArgs += '--resume' }
    & $python -u $runner @runArgs --output $output
    if ($LASTEXITCODE -ne 0) { throw "VPG layer comparison failed for $Benchmark" }
    $summaryOutput = $output.Replace('.csv', '_summary.csv')
    $summaryArgs = @($summaryOutput)
    if ($Benchmark -eq 'LOOCV') { $summaryArgs = @('--output', $summaryOutput) }
    & $python $summary $output @summaryArgs
    if ($LASTEXITCODE -ne 0) { throw "VPG summary failed for $Benchmark" }
} finally {
    Pop-Location
}
