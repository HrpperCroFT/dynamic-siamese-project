param(
    [string]$DataRoot,
    [ValidatePattern('^[1-9][0-9]*(,[1-9][0-9]*)*$')]
    [string]$Seeds = '1,2,3,4,5',
    [ValidateRange(1, 600)]
    [int]$EpisodesPerSeed = 600,
    [string]$EpisodeManifest,
    [ValidateRange(0, 1225)]
    [int]$MaxPositivePairs = 250,
    [switch]$Pilot
)

$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    if (-not $DataRoot) {
        $DataRoot = if (Test-Path data/bscd_fsl) { 'data/bscd_fsl' } else { '../../data/bscd_fsl' }
    }
    $python = if (Test-Path .venv/Scripts/python.exe) { './.venv/Scripts/python.exe' }
              else { '../../.venv/Scripts/python.exe' }
    $name = 'bscd_fsl_support'
    $episodes = $EpisodesPerSeed
    $progressEvery = 20
    $extra = @('--nested-supports')
    if ($EpisodeManifest) {
        $manifestPath = (Resolve-Path -LiteralPath $EpisodeManifest).Path
        $extra = @('--episode-manifest', $manifestPath)
        $manifestHash = (Get-FileHash -LiteralPath $manifestPath).Hash.Substring(0, 12).ToLowerInvariant()
        $name += "_manifest_$manifestHash"
    }
    if ($MaxPositivePairs -ne 250) { $name += "_pairs$MaxPositivePairs" }
    if ($Pilot) {
        $episodes = 1
        $progressEvery = 1
        $Seeds = '1'
        $name += '_pilot'
        $extra += @('--profile-runtime', '--require-existing-checkpoints')
    } else {
        if ($episodes -ne 600) { $name += "_ep$episodes" }
        if ($Seeds -ne '1,2,3,4,5') { $name += '_seeds' + $Seeds.Replace(',', '-') }
    }
    if (@($Seeds.Split(',') | Select-Object -Unique).Count -ne $Seeds.Split(',').Count) {
        throw 'Source seeds must be unique'
    }
    $output = "results/$name.csv"
    if (Test-Path -LiteralPath $output) { $extra += '--resume' }
    $runArgs = @(
        '--data-root', $DataRoot, '--shots', '5,20,50', '--way', '5',
        '--queries-per-class', '15', '--seeds', $Seeds, '--episodes-per-seed', $episodes,
        '--progress-every', $progressEvery, '--device', 'cuda',
        '--arches', 'baseline-rn18,protonet-rn18,vpg-resnet-l4,hyper-sym,tsa-resnet18',
        '--feature-level', 'l4', '--adapt-epochs', '10', '--n-kernels', '2',
        '--out-ch', '16', '--lr-side', '0.0003',
        '--target-image-cache', '1024', '--hyper-pair-batch-size', '64',
        '--hyper-kernel-bank-size', '32', '--max-adapt-pos-pairs-per-class', "$MaxPositivePairs",
        '--direct-hyper-pair', '--output', $output
    )
    & $python -u scripts/run_bscd_fsl.py @runArgs @extra
    if ($LASTEXITCODE -ne 0) { throw 'BSCD-FSL run failed' }
    & $python scripts/analysis/summarize_benchmark_csv.py $output "results/${name}_summary.csv"
    if ($LASTEXITCODE -ne 0) { throw 'BSCD-FSL summary failed' }
} finally {
    Pop-Location
}
