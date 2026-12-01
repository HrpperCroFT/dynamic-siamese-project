param(
    [string]$DataRoot,
    [string]$EpisodeManifest,
    [switch]$Pilot,
    [switch]$Dense
)

$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    if (-not $DataRoot) {
        $DataRoot = if (Test-Path data/meta_omnium) { 'data/meta_omnium' }
                    else { '../../data/meta_omnium' }
    }
    $DataRoot = (Resolve-Path -LiteralPath $DataRoot).Path
    $python = if (Test-Path .venv/Scripts/python.exe) { './.venv/Scripts/python.exe' }
              else { '../../.venv/Scripts/python.exe' }
    $arches = 'baseline-rn18,protonet-rn18,linear-rn18,cosclf-rn18,hyper-sym,tsa-resnet18,vpg-resnet-l3'
    $suffix = if ($Dense) { '_dense' } else { '' }
    if ($Dense) { $arches = 'relationgcn-full' }
    $seeds = '1,2,3,4,5'
    $episodes = 600
    if ($Pilot) {
        $suffix += '_pilot'
        $seeds = '1'
        $episodes = 40
    }
    $output = "results/meta_omnium_final${suffix}.csv"
    $runArgs = @(
        '--data-root', $DataRoot, '--shots', 'variable,5',
        '--way', '5', '--queries-per-class', '5',
        '--seeds', $seeds, '--episodes-per-seed', $episodes, '--arches', $arches,
        '--feature-level', 'l4', '--adapt-epochs', '10',
        '--n-kernels', '2', '--out-ch', '16', '--lr-side', '0.0003',
        '--target-image-cache', '1024', '--hyper-pair-batch-size', '64',
        '--direct-hyper-pair', '--output', $output
    )
    if ($EpisodeManifest) {
        $runArgs += @('--episode-manifest', (Resolve-Path -LiteralPath $EpisodeManifest).Path)
    }
    if (Test-Path -LiteralPath $output) { $runArgs += '--resume' }
    & $python -u scripts/run_meta_omnium.py @runArgs
    if ($LASTEXITCODE -ne 0) { throw 'Meta Omnium runner failed' }
    & $python scripts/analysis/summarize_benchmark_csv.py $output "results/meta_omnium_final${suffix}_summary.csv"
    if ($LASTEXITCODE -ne 0) { throw 'Meta Omnium summary failed' }
} finally {
    Pop-Location
}
