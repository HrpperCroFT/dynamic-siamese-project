param(
    [int[]]$Epochs = @(5, 10, 15),
    [string[]]$Modes = @('stride2', 'plain-block', 'residual-block',
                         'depthwise-residual', 'dynamic-residual', 'maxpool')
)

$ErrorActionPreference = 'Stop'
& "$PSScriptRoot\run_hypersym_spatial_downsample.ps1" `
    -Modes $Modes -Epochs $Epochs -LogSupportBce `
    -OutputPrefix hypersym_spatial_refinement_k10_l3
