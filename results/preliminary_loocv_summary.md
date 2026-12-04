# Preliminary six-domain LOOCV results

K=10, 50 classes per domain, 10 query images per class, at least 25 images per eligible class. All matched rows reuse the E29 episodes and frozen ResNet-18 checkpoints. Baselines are from E29. The selected Hyper-Sym row comes from the E31 follow-up on those same episodes and uses layer4 for the generator and convolution, 10 support epochs at LR 0.0003, two kernels, 16 output channels per kernel, GAP, alpha initialization 0.1 and inference scale 1.

Cells show mean [95% Student-t interval], in percent or percentage points for deltas. Intervals use five paired episode seeds, averaging the six fixed folds within each seed for overall estimates. They do not account for selecting configurations or comparing multiple methods. These are exploratory results on the internal benchmark.

## Overall methods

| Method | Accuracy@1 | Class-profile pair accuracy | Direct pair accuracy |
| --- | --- | --- | --- |
| tsa-resnet18 | 62.13 [61.51, 62.75] | 89.62 [88.82, 90.41] | — |
| cosclf-rn18 | 50.69 [50.03, 51.34] | 83.93 [83.45, 84.41] | — |
| vpg-resnet-l4 | 50.00 [49.51, 50.49] | 80.58 [79.94, 81.23] | — |
| linear-rn18 | 47.59 [46.83, 48.35] | 82.30 [81.96, 82.64] | — |
| protonet-rn18 | 47.25 [47.00, 47.50] | 79.66 [79.03, 80.28] | — |
| Hyper-Sym (10 epochs) | 45.96 [45.41, 46.51] | 84.50 [83.75, 85.26] | 86.98 [86.55, 87.40] |
| relationnet-rn18 | 45.57 [44.91, 46.23] | 76.97 [76.07, 77.88] | — |
| relationgcn-full | 43.49 [42.64, 44.35] | 85.30 [84.90, 85.71] | — |
| relationgcn | 39.00 [37.72, 40.28] | 81.19 [80.15, 82.23] | — |
| vpg-resnet-l3 | 32.23 [30.78, 33.68] | 64.50 [63.63, 65.37] | — |
| baseline-rn18 | 31.02 [30.26, 31.78] | 70.70 [70.18, 71.21] | — |

## Accuracy@1 by fold

| Fold | Hyper-Sym | tsa-resnet18 | cosclf-rn18 | Best comparator | Best comparator mean | Hyper-Sym minus tsa-resnet18 | Hyper-Sym minus cosclf-rn18 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| aircraft | 28.92 [27.77, 30.07] | 50.88 [48.70, 53.06] | 30.56 [28.11, 33.01] | tsa-resnet18 | 50.88 [48.70, 53.06] | -21.96 [-24.07, -19.85] | -1.64 [-3.57, +0.29] |
| cars | 29.72 [26.05, 33.39] | 46.48 [42.69, 50.27] | 33.56 [32.81, 34.31] | tsa-resnet18 | 46.48 [42.69, 50.27] | -16.76 [-18.77, -14.75] | -3.84 [-7.21, -0.47] |
| cub | 46.84 [44.38, 49.30] | 62.12 [60.25, 63.99] | 52.48 [50.93, 54.03] | tsa-resnet18 | 62.12 [60.25, 63.99] | -15.28 [-18.82, -11.74] | -5.64 [-9.23, -2.05] |
| dogs | 58.64 [56.84, 60.44] | 69.00 [67.22, 70.78] | 64.96 [62.40, 67.52] | tsa-resnet18 | 69.00 [67.22, 70.78] | -10.36 [-11.90, -8.82] | -6.32 [-8.36, -4.28] |
| flowers | 70.40 [68.04, 72.76] | 87.36 [85.68, 89.04] | 75.04 [72.60, 77.48] | tsa-resnet18 | 87.36 [85.68, 89.04] | -16.96 [-19.74, -14.18] | -4.64 [-7.48, -1.80] |
| nabirds | 41.24 [37.69, 44.79] | 56.96 [54.49, 59.43] | 47.52 [46.00, 49.04] | tsa-resnet18 | 56.96 [54.49, 59.43] | -15.72 [-18.59, -12.85] | -6.28 [-9.86, -2.70] |
| All | 45.96 [45.41, 46.51] | 62.13 [61.51, 62.75] | 50.69 [50.03, 51.34] | tsa-resnet18 | 62.13 [61.51, 62.75] | -16.17 [-16.60, -15.75] | -4.73 [-5.46, -3.99] |

## Class-profile pair accuracy by fold

| Fold | Hyper-Sym | tsa-resnet18 | relationgcn-full | Best comparator | Best comparator mean | Hyper-Sym minus tsa-resnet18 | Hyper-Sym minus relationgcn-full |
| --- | --- | --- | --- | --- | --- | --- | --- |
| aircraft | 78.63 [75.46, 81.81] | 87.42 [86.21, 88.63] | 81.57 [78.96, 84.18] | tsa-resnet18 | 87.42 [86.21, 88.63] | -8.78 [-12.17, -5.40] | -2.94 [-4.87, -1.01] |
| cars | 79.90 [77.44, 82.35] | 84.19 [80.23, 88.14] | 80.58 [77.48, 83.67] | tsa-resnet18 | 84.19 [80.23, 88.14] | -4.29 [-7.26, -1.32] | -0.68 [-3.32, +1.96] |
| cub | 86.23 [84.43, 88.04] | 91.69 [90.66, 92.72] | 86.84 [84.31, 89.38] | tsa-resnet18 | 91.69 [90.66, 92.72] | -5.46 [-7.03, -3.89] | -0.61 [-1.99, +0.76] |
| dogs | 91.17 [89.37, 92.97] | 93.78 [92.65, 94.91] | 87.00 [85.42, 88.57] | tsa-resnet18 | 93.78 [92.65, 94.91] | -2.61 [-3.66, -1.55] | +4.17 [+2.75, +5.59] |
| flowers | 90.40 [88.11, 92.69] | 95.31 [94.90, 95.72] | 93.28 [91.70, 94.86] | tsa-resnet18 | 95.31 [94.90, 95.72] | -4.91 [-6.86, -2.95] | -2.88 [-5.98, +0.21] |
| nabirds | 80.68 [77.67, 83.69] | 85.32 [82.86, 87.79] | 82.53 [80.83, 84.24] | tsa-resnet18 | 85.32 [82.86, 87.79] | -4.64 [-6.83, -2.45] | -1.85 [-4.58, +0.88] |
| All | 84.50 [83.75, 85.26] | 89.62 [88.82, 90.41] | 85.30 [84.90, 85.71] | tsa-resnet18 | 89.62 [88.82, 90.41] | -5.12 [-5.99, -4.24] | -0.80 [-1.56, -0.04] |

## Direct Hyper-Sym pair accuracy by fold

| Fold | Direct pair accuracy |
| --- | --- |
| aircraft | 81.58 [79.20, 83.96] |
| cars | 82.02 [81.17, 82.87] |
| cub | 88.48 [87.21, 89.75] |
| dogs | 93.12 [92.35, 93.88] |
| flowers | 93.02 [91.53, 94.50] |
| nabirds | 83.65 [81.09, 86.21] |

Direct pair ranking uses a single Hyper-Sym similarity per image pair. The common comparison instead uses cosine similarity between query class-score vectors. Direct scores have no same-definition entries for the other classifiers in E29.

## Spatial and training-budget ablations

### E31 (application layer and epochs)

| Variant | Epochs | Accuracy@1 | Direct pair accuracy |
| --- | --- | --- | --- |
| l1 | 5 | 35.19 [34.31, 36.07] | 77.76 [76.71, 78.82] |
| l1_epochs10 | 10 | 35.64 [34.81, 36.47] | 78.02 [77.29, 78.74] |
| l1_epochs20 | 20 | 33.73 [32.95, 34.51] | 76.65 [75.43, 77.87] |
| l2 | 5 | 35.52 [34.54, 36.50] | 79.06 [78.12, 79.99] |
| l2_epochs10 | 10 | 36.83 [35.72, 37.95] | 79.82 [78.94, 80.69] |
| l2_epochs20 | 20 | 35.87 [35.03, 36.71] | 78.30 [77.50, 79.09] |
| l3 | 5 | 38.89 [37.98, 39.79] | 82.34 [81.52, 83.16] |
| l3_epochs10 | 10 | 42.09 [40.95, 43.22] | 83.36 [82.69, 84.03] |
| l3_epochs20 | 20 | 42.15 [41.30, 43.00] | 82.93 [81.95, 83.91] |
| l4 | 5 | 44.11 [42.68, 45.53] | 86.40 [85.95, 86.85] |
| l4_epochs10 | 10 | 45.96 [45.41, 46.51] | 86.98 [86.55, 87.40] |
| l4_epochs20 | 20 | 46.00 [45.45, 46.55] | 86.20 [85.78, 86.63] |

### E32 (spatial downsampling)

| Variant | Epochs | Accuracy@1 | Direct pair accuracy |
| --- | --- | --- | --- |
| learned | 10 | 42.43 [41.40, 43.46] | 83.18 [82.42, 83.93] |
| none | 10 | 42.09 [40.95, 43.22] | 83.36 [82.69, 84.03] |
| stride2 | 10 | 42.30 [41.02, 43.58] | 83.51 [82.85, 84.18] |

### E33 (residual refinements)

| Variant | Epochs | Accuracy@1 | Direct pair accuracy |
| --- | --- | --- | --- |
| depthwise-residual_epochs10 | 10 | 40.53 [39.03, 42.04] | 83.20 [82.45, 83.95] |
| depthwise-residual_epochs15 | 15 | 41.25 [39.57, 42.93] | 83.32 [82.76, 83.87] |
| depthwise-residual_epochs5 | 5 | 39.08 [38.10, 40.06] | 82.87 [82.12, 83.63] |
| dynamic-residual_epochs10 | 10 | 40.38 [39.23, 41.53] | 82.77 [81.97, 83.58] |
| dynamic-residual_epochs15 | 15 | 40.95 [40.05, 41.84] | 83.16 [82.23, 84.09] |
| dynamic-residual_epochs5 | 5 | 39.41 [38.48, 40.33] | 83.00 [82.21, 83.79] |
| maxpool_epochs10 | 10 | 40.95 [39.23, 42.66] | 82.70 [81.59, 83.80] |
| maxpool_epochs15 | 15 | 42.17 [41.50, 42.83] | 82.55 [81.76, 83.34] |
| maxpool_epochs5 | 5 | 38.19 [37.86, 38.52] | 81.76 [80.44, 83.09] |
| plain-block_epochs10 | 10 | 38.57 [37.35, 39.80] | 82.08 [81.03, 83.13] |
| plain-block_epochs15 | 15 | 39.15 [37.85, 40.46] | 82.54 [80.92, 84.17] |
| plain-block_epochs5 | 5 | 36.33 [35.22, 37.43] | 81.29 [80.42, 82.16] |
| residual-block_epochs10 | 10 | 39.56 [38.06, 41.06] | 83.34 [82.57, 84.10] |
| residual-block_epochs15 | 15 | 40.61 [39.61, 41.60] | 83.33 [82.48, 84.18] |
| residual-block_epochs5 | 5 | 37.76 [36.64, 38.88] | 82.66 [81.98, 83.34] |
| stride2_epochs10 | 10 | 42.30 [41.02, 43.58] | 83.51 [82.85, 84.18] |
| stride2_epochs15 | 15 | 42.36 [41.39, 43.33] | 83.12 [82.64, 83.61] |
| stride2_epochs5 | 5 | 39.49 [38.13, 40.85] | 82.47 [81.71, 83.23] |

### E34 (long adaptation)

| Variant | Epochs | Accuracy@1 | Direct pair accuracy |
| --- | --- | --- | --- |
| l3 | 20 | 42.41 [41.62, 43.20] | 82.91 [81.98, 83.84] |
| l3 | 25 | 42.82 [41.74, 43.90] | 82.81 [81.96, 83.66] |
| l3 | 30 | 42.91 [41.58, 44.23] | 82.47 [81.12, 83.83] |
| l4 | 20 | 46.00 [45.45, 46.55] | 86.20 [85.78, 86.63] |
| l4 | 25 | 46.05 [44.86, 47.25] | 86.26 [85.50, 87.02] |
| l4 | 30 | 45.61 [44.29, 46.92] | 86.01 [85.36, 86.67] |
