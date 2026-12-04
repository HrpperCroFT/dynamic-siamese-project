param(
    [string]$DataRoot,
    [switch]$Pilot,
    [switch]$SixDomains,
    [switch]$TenQueries
)

$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    if ($TenQueries -and -not $SixDomains) { throw '-TenQueries requires -SixDomains' }
    if (-not $DataRoot) {
        $DataRoot = if (Test-Path data/meta_omnium) { 'data/meta_album_micro' }
                    else { '../../data/meta_album_micro' }
    }
    $python = if (Test-Path .venv/Scripts/python.exe) { './.venv/Scripts/python.exe' }
              else { '../../.venv/Scripts/python.exe' }
    $prepareArgs = @('--data-root', $DataRoot)
    if ($SixDomains) { $prepareArgs += '--six-domains' }
    & $python scripts/prepare_meta_album_micro.py @prepareArgs
    if ($LASTEXITCODE -ne 0) { throw 'Meta-Album Micro preparation failed' }

    $seeds = '1,2,3'
    $episodes = 150
    $name = 'meta_album_micro_support'
    $shots = '5,10,20'
    $queries = '5'
    $arches = 'baseline-rn18,protonet-rn18,vpg-resnet-l3,hyper-sym,tsa-resnet18'
    $extraArgs = @()
    if ($SixDomains) {
        $episodes = 50
        $name = 'meta_album_micro_six_domains'
        $shots = '10,20,30'
        $arches = 'protonet-rn18,hyper-sym,tsa-resnet18'
        $extraArgs = @(
            '--targets', 'FNG_Micro,TEX_ALOT_Micro,PLK_Micro,DOG_Micro,RSICB_Micro,ACT_40_Micro',
            '--target', 'PLK_Micro=PLK_Micro',
            '--target', 'DOG_Micro=DOG_Micro',
            '--target', 'RSICB_Micro=RSICB_Micro',
            '--target', 'ACT_40_Micro=ACT_40_Micro',
            '--hyper-kernel-bank-size', '32'
        )
    }
    if ($TenQueries) {
        $queries = '10'
        $seeds = '1,2,3,4,5'
        $name += '_q10'
        $arches += ',vpg-resnet-l3,vpg-resnet-l4'
        $manifest = "results/$name.reference.json"
        & $python scripts/extend_meta_album_queries.py results/meta_album_micro_six_domains.csv.episodes.json $manifest --data-root $DataRoot
        if ($LASTEXITCODE -ne 0) { throw '10-query manifest preparation failed' }
        $extraArgs += @('--episode-manifest', $manifest, '--require-existing-checkpoints')
    }
    if ($Pilot) {
        $seeds = '1'
        $episodes = if ($SixDomains) { 1 } else { 4 }
        $name += '_pilot'
    }
    $output = "results/$name.csv"
    $runArgs = @(
        '--data-root', $DataRoot, '--shots', $shots, '--way', '5',
        '--queries-per-class', $queries, '--seeds', $seeds, '--episodes-per-seed', $episodes,
        '--arches', $arches,
        '--feature-level', 'l4', '--adapt-epochs', '10', '--n-kernels', '2',
        '--out-ch', '16', '--lr-side', '0.0003',
        '--target-image-cache', '1024', '--hyper-pair-batch-size', '64',
        '--direct-hyper-pair', '--output', $output
    ) + $extraArgs
    if (Test-Path -LiteralPath $output) { $runArgs += '--resume' }
    & $python -u scripts/run_meta_album_micro.py @runArgs
    if ($LASTEXITCODE -ne 0) { throw 'Meta-Album Micro runner failed' }
    & $python scripts/analysis/summarize_benchmark_csv.py $output "results/${name}_summary.csv"
    if ($LASTEXITCODE -ne 0) { throw 'Meta-Album Micro summary failed' }
} finally {
    Pop-Location
}
