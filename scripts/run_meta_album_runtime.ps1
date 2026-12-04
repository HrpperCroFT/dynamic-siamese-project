$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $python = if (Test-Path .venv/Scripts/python.exe) { './.venv/Scripts/python.exe' }
              else { '../../.venv/Scripts/python.exe' }
    $data = if (Test-Path data/meta_omnium) { 'data' } else { '../../data' }
    $output = 'results/meta_album_micro_runtime.csv'
    $reference = 'results/meta_album_micro_six_domains_q10.reference.json'
    $runArgs = @(
        '--data-root', (Join-Path $data 'meta_album_micro'),
        '--targets', 'FNG_Micro,TEX_ALOT_Micro',
        '--shots', '10,20,30', '--way', '5', '--queries-per-class', '10',
        '--seeds', '1', '--episodes-per-seed', '4', '--progress-every', '1',
        '--feature-level', 'l4', '--adapt-epochs', '10', '--n-kernels', '2',
        '--out-ch', '16', '--lr-side', '0.0003',
        '--target-image-cache', '1024', '--hyper-pair-batch-size', '64',
        '--hyper-kernel-bank-size', '32', '--profile-runtime', '--device', 'cuda',
        '--episode-manifest', $reference, '--require-existing-checkpoints',
        '--output', $output
    )
    if (Test-Path -LiteralPath $output) { $runArgs += '--resume' }
    & $python -u scripts/run_meta_album_micro.py @runArgs --arches 'baseline-rn18,protonet-rn18,linear-rn18,cosclf-rn18,relationnet-rn18,relationgcn,relationgcn-full,hyper-sym,tsa-resnet18,vpg-resnet-l3,vpg-resnet-l4'
    if ($LASTEXITCODE -ne 0) { throw 'Meta-Album timing run failed' }
} finally {
    Pop-Location
}
