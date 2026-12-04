# Reference-conditioned kernel generation for cross-domain few-shot similarity

## 1. Task

**Current preliminary result.** The configuration fixed for the next
evaluation uses layer4 GAP as the generator input, applies the kernels to
layer4 and adapts for 10 epochs. At K=10 on the six internal domains it
achieves 45.96% accuracy@1 (95% CI 45.41–46.51), 84.50% class-profile pair
accuracy (83.75–85.26) and 86.98% direct pair accuracy (86.55–87.40).
It ranks third of eleven on class-profile pair accuracy behind TSA and dense
RelationGCN and sixth on accuracy@1 after adding VPG-L4. The paired differences from TSA are
−16.17 points in accuracy@1 (95% CI −16.60 to −15.75) and −5.12 points
in class-profile pair accuracy (−5.99 to −4.24). Against dense RelationGCN
the class-profile difference is −0.80 points (−1.56 to −0.04). Direct
pair accuracy measures Hyper-Sym's own similarity function.

See the [consolidated report](results/preliminary_loocv_summary.md) for
fold results, paired differences and ablations with 95% intervals. The
intervals describe five seeds on fixed domains and omit configuration
selection uncertainty. The internal benchmark results are preliminary.
Section 9 reports the completed Meta Omnium and Meta-Album Micro evaluations.

The goal is to compare images from novel classes that were not present among the training classes. Given an image pair, the model produces a similarity score. Quality is measured by how often a randomly sampled same-class pair scores higher than a different-class pair.

The experiment uses leave-one-dataset-out (LOOCV): one dataset is held out as the target domain, while the other five are source domains for the baseline encoder. In the target domain, `K` support images per class are selected for adaptation and 10 disjoint query images per class are used for evaluation. We use `K = 5, 10, 15` and five seeds per fold.

## 2. Proposed architecture

The shared encoder is a ResNet18 trained on source data. Its parameters are frozen during target adaptation in the main comparisons. Hyper and Hyper-Sym use `layer4` features (512 × 7 × 7): two personalized 3 × 3 convolution kernels are generated from a reference image, each with 16 output channels. The kernels are applied to the second image's feature map using grouped convolution. After BatchNorm, GELU, and global average pooling, the resulting features are concatenated and an MLP produces the comparison score.

The one-directional Hyper method adds the comparison head output to cosine similarity between embeddings:

`s(a,b) = cos(e(a),e(b)) + α h(a→b)`.

In the current implementation, `α` defaults to the small value `0.1` (configurable from the CLI). Hyper-Sym averages the head outputs in both directions, `a→b` and `b→a`, while keeping the shared cosine residual. Hyper-Pure uses the learned head output without the cosine residual. Nonspatial is an ablation with one globally generated kernel. A controlled `α=0/0.01/0.1` ablation found no reliable gain from nonzero initialization; the original E7/E8 tables used `α=0`. See E9 in [`experiments.md`](experiments.md) for details and conclusions.

During adaptation, Hyper comparators optimize the generator and head using support pairs: all positive within-class combinations and a comparable number of negative pairs. Training uses BCE-with-logits on `5 × similarity`, usually five adaptation epochs, and AdamW with `lr=3e-4` without a scheduler. The number of optimizer updates depends on K; a K=5 check improved when its update budget matched K=10. Query images are not used to select epochs. See E10 in [`experiments.md`](experiments.md) for pooling, scheduler, and update-budget results.

### Dynamic-head scale at inference

In Hyper-Sym, the coefficient `α` learned during adaptation controls the symmetric dynamic head's contribution. We also tested a fixed post-adaptation multiplier `s`: class scores average `cos(e(q),e(support)) + s·α·h_sym(q,support)`. The current standard remains `s=1`; `s=0.5` and `s=0.75` are retained as sensitivity candidates, not replacements for the standard.

An exploratory post-hoc sweep on the first five development seeds gave 47.07% at `s=0.5`, 46.87% at `s=0.75`, and 46.40% at `s=1`; those query labels were used during scale exploration. On ten new seeds 11–20 with full K=10 adaptation, the results were 45.42%, 45.39%, and 45.10%, respectively: paired differences from `s=1` were +0.32 pp (95% CI −0.02…+0.67) for `s=0.5` and +0.29 pp (+0.16…+0.41) for `s=0.75`. On the next fresh set, seeds 21–30, results were 46.16%, 46.24%, and 46.03%; differences were +0.13 pp (−0.07…+0.33) and +0.21 pp (+0.07…+0.35). Across seeds 11–30, the descriptive paired difference was +0.23 pp for `s=0.5` (95% CI +0.04…+0.41) and +0.25 pp for `s=0.75` (+0.16…+0.34). The gain is small, varies by domain, and should not be read as a major improvement.

We separately tested per-episode calibration using two held-out support images per class. Selected scales varied widely and did not improve query top-1 over `s=1`. That setup adapted on only eight examples, so its absolute accuracy is not directly comparable with full K=10 adaptation. E23–E26 in [`experiments.md`](experiments.md) contain the protocols, detailed results, intervals, and limitations.

The default class score averages query scores over all support examples. On new seeds, we compared the mean of the top three scores with the mean over all ten supports: accuracy@1 fell by 0.67 pp (95% CI −1.30…−0.04), so the standard mean aggregation remains (E27 in [`experiments.md`](experiments.md)).

We also tested an auxiliary episodic classification loss during Hyper-Sym adaptation with a pre-fixed weight of 0.1. Across six domains and ten new seeds, the paired difference from standard Hyper-Sym was +0.22 pp in accuracy@1 (95% CI −0.27 to +0.70) and +0.25 pp in pair accuracy (−0.02 to +0.52); both intervals include zero. Mean adaptation time increased about 2.5×. This variant is not included in the main method; see E28 in [`experiments.md`](experiments.md) for the protocol and artifacts.

## 3. Compared methods

In the main LOOCV run, all methods start from the same source checkpoint and use the same support/query samples. The encoder is frozen for every method except Fine-tune.

- **Cross-domain baseline** — cosine similarity between embeddings, without target adaptation.
- **ProtoNet** — class prototypes are computed from support; query embeddings are compared with prototypes, and pair scores are similarities between posterior vectors for two images.
- **Linear** — a linear probe trained on support.
- **CosClf** — a cosine classifier trained on support.
- **RelationNet** — an MLP comparison head on image-pair embeddings, without kernel generation.
- **BN-adapt** — update BatchNorm statistics using support.
- **Fine-tune** — target adaptation of `layer4` and the embedding head of the original Siamese model.
- **RelationGCN** — task-specific support-guided adaptation, described below.
- **Nonspatial, Hyper-Pure, Hyper, Hyper-Sym** — reference-conditioned comparator variants.

### What RelationGCN means in this project

This is an adaptation of the idea of support-guided spatial feature enhancement, not an exact reproduction of the original RelationGCN or its original training protocol. A frozen ResNet18 computes `layer3` feature maps (256 channels). Local depthwise 3 × 3 kernels are generated from the reference feature map for each spatial position and channel; their responses are mixed, and the enhancement is added through a learned residual gate. Pair scoring is symmetric, and the enhancer is trained on target support while the original encoder remains frozen.

The implementation deliberately avoids globally generated dense `C × C` kernels, which would require a very large generator and substantial computation. The current RelationGCN is a separate lightweight per-position depthwise adaptation. Conclusions apply to this variant. In particular, old runs from before the implementation was corrected must not be combined with the new tables: the old ranking (including wins on Cars, Flowers, and Aircraft reported by the user) came from a different code version. In the new final runs, RelationGCN leads on Flowers, while Hyper-Sym leads on the other five folds.

## 4. Datasets and sampling protocol

Six target domains are used: CUB200, Cars196, Stanford Dogs, Oxford Flowers 102, NABirds, and FGVC Aircraft. In each fold, each of the five source domains is capped at a shared budget of 50 classes × 27 images per class: 1,350 images per domain and 6,750 images per fold. Aircraft limits the number of classes to 50, while NABirds limits the number of images per class to 27.

Each target fold uses 50 classes. This subset is fixed across seeds; support and query images are shuffled using separate seeds and do not overlap, with 10 query images per class. For NABirds, evaluation uses a fixed sample of 50 classes, although the dataset contains 550 classes in the split used here.

For pair accuracy, five positive and five negative pairs are randomly sampled per query class. All sampled positive scores are then compared with all sampled negative scores. This estimates pair accuracy from sampled pairs rather than exhaustively enumerating every possible image pair. Each table entry is the mean across five seeds; `±` is the standard deviation across seeds within a fold. Summary values across the six folds are the unweighted mean of fold-level means and fold-level standard deviations, respectively.

## 5. Main results: frozen encoder, K = 5/10/15

Each cell shows `mean across six folds ± mean seed standard deviation across folds`. The baseline is shown separately as mean cross-domain pair accuracy.

| Method | K=5 | K=10 | K=15 |
|---|---:|---:|---:|
| Cross-domain baseline | 0.7280 | 0.7282 | 0.7216 |
| ProtoNet | 0.7902 ± 0.0187 | 0.8057 ± 0.0216 | 0.8094 ± 0.0141 |
| Linear | 0.7430 ± 0.0223 | 0.7455 ± 0.0256 | 0.7409 ± 0.0243 |
| RelationNet | 0.6765 ± 0.0262 | 0.6965 ± 0.0240 | 0.6980 ± 0.0249 |
| RelationGCN (adaptation) | 0.7858 ± 0.0181 | 0.8322 ± 0.0174 | 0.8506 ± 0.0172 |
| BN-adapt | 0.7588 ± 0.0198 | 0.7510 ± 0.0217 | 0.7457 ± 0.0163 |
| Nonspatial | 0.7252 ± 0.0245 | 0.7920 ± 0.0232 | 0.8293 ± 0.0155 |
| Hyper-Pure | 0.7405 ± 0.0248 | 0.8222 ± 0.0182 | 0.8527 ± 0.0176 |
| Hyper | 0.7651 ± 0.0288 | 0.8330 ± 0.0205 | 0.8554 ± 0.0176 |
| CosClf | 0.7762 ± 0.0167 | 0.7802 ± 0.0225 | 0.7756 ± 0.0226 |
| Fine-tune | 0.7875 ± 0.0205 | 0.8324 ± 0.0128 | 0.8591 ± 0.0124 |
| **Hyper-Sym** | **0.8135 ± 0.0185** | **0.8663 ± 0.0164** | **0.8821 ± 0.0169** |

### RelationGCN and Hyper-Sym by fold

Cells show `RelationGCN / Hyper-Sym`; bold marks the higher mean. These are fresh runs with the corrected RelationGCN adaptation.

| Target fold | K=5 | K=10 | K=15 |
|---|---:|---:|---:|
| CUB | 0.8349 / **0.8477** | 0.8616 / **0.8869** | 0.8599 / **0.8958** |
| Cars | 0.6785 / **0.7539** | 0.7617 / **0.8177** | 0.7937 / **0.8268** |
| Dogs | 0.8338 / **0.8980** | 0.8519 / **0.9330** | 0.8681 / **0.9406** |
| Flowers | **0.8836** / 0.8614 | **0.9274** / 0.9245 | **0.9458** / 0.9350 |
| NABirds | 0.7604 / **0.7803** | 0.7986 / **0.8307** | 0.8065 / **0.8587** |
| Aircraft | 0.7236 / **0.7395** | 0.7918 / **0.8047** | 0.8298 / **0.8356** |

Hyper-Sym has the highest fold-averaged score at all three K values and beats RelationGCN on five of six domains. RelationGCN leads on Flowers for every K. Both spatial/hypernetwork methods improve on average as K grows; RelationNet remains substantially below the baseline, while Linear changes little.

Hyper-Sym does not improve equally on every domain. For example, at K=15 it leads RelationGCN by 7.25 percentage points on Dogs, while RelationGCN leads by 1.08 points on Flowers. These differences are descriptive and should not be treated as a strict significance test with only five seeds.

Four ideas for Hyper-Sym were subsequently evaluated on the same K=10 LOOCV episodes with five seeds: query profiles against support classes, a compact dynamic block, source-pair pretraining of the generator/head, and an additional layer3 branch alongside layer4. None showed a convincing accuracy gain. The compact no-skip variant stayed close (−0.77 percentage points) while using about 14 times fewer trainable parameters and adapting about 2.7 times faster, so it may serve as a lighter option. The residual-skip variant performed clearly worse. Source pretraining and the extra layer3 branch were statistically indistinguishable from the original Hyper-Sym. Details and intervals are in E12–E15 of [`experiments.md`](experiments.md).

A further kernel diagnostic showed a large gap: substituting a support example's kernel from the same class increased pair accuracy by 4.96 percentage points, while a kernel from another class reduced accuracy close to chance. This diagnostic uses the query label only to select a kernel and is not a deployable method. Giving the generator a compact 2×2 spatial map of layer4 alongside the GAP vector did not change accuracy. Together these results point to support-to-query kernel transfer as a promising area to improve. See E16–E17 of [`experiments.md`](experiments.md).

### Standard classification evaluation on ResNet-18, K=10

A new six-fold LOOCV was run to compare methods using standard query
classification accuracy: five seeds, 50 classes, 10 support and 10 query
images per class. Every selected target class has at least 25 images. All
methods in a fold use the same frozen source-trained ResNet-18 checkpoint and
identical support/query examples. Their feature insertion points follow their
architectures: final pooled GAP for ProtoNet/Linear/Cosine/RelationNet, layer4
for Hyper-Sym, layer3 for RelationGCN, layer3 or layer4 for the VPG port, and multiple ResNet
stages for TSA.

**Top-1 accuracy (mean over six domains; seed-level 95% CI):**

| Method | Mean | 95% CI |
|---|---:|---:|
| ResNet-18 baseline | 31.02% | 30.26–31.78% |
| ProtoNet | 47.25% | 47.00–47.50% |
| Linear | 47.59% | 46.83–48.35% |
| Cosine classifier | 50.69% | 50.03–51.34% |
| RelationNet | 45.57% | 44.91–46.23% |
| RelationGCN depthwise | 39.00% | 37.72–40.28% |
| RelationGCN dense | 43.49% | 42.64–44.35% |
| Hyper-Sym | 44.11% | 42.68–45.53% |
| VPG ResNet-L3 (port) | 32.23% | 30.78–33.68% |
| VPG ResNet-L4 (port) | 50.00% | 49.51–50.49% |
| **TSA ResNet-18** | **62.13%** | **61.51–62.75%** |

**Pair accuracy — cosine between class-score vectors (secondary metric):**

| Method | Mean | 95% CI |
|---|---:|---:|
| ResNet-18 baseline | 70.70% | 70.18–71.21% |
| ProtoNet | 79.66% | 79.03–80.28% |
| Linear | 82.30% | 81.96–82.64% |
| Cosine classifier | 83.93% | 83.45–84.41% |
| RelationNet | 76.97% | 76.07–77.88% |
| RelationGCN depthwise | 81.19% | 80.15–82.23% |
| RelationGCN dense | 85.30% | 84.90–85.71% |
| Hyper-Sym | 83.55% | 82.73–84.36% |
| VPG ResNet-L3 (port) | 64.50% | 63.63–65.37% |
| VPG ResNet-L4 (port) | 80.58% | 79.94–81.23% |
| **TSA ResNet-18** | **89.62%** | **88.82–90.41%** |

TSA exceeds Hyper-Sym by 18.03 percentage points in top-1 (paired 95% CI
16.55–19.50) and 6.07 points in class-score pair accuracy (4.87–7.27). Dense
RelationGCN exceeds its depthwise variant by 4.49 points in top-1 (2.81–6.18),
but averages 184.8 s and 4,144 MB versus 110.3 s and 1,302 MB. Hyper-Sym and
dense RelationGCN are not distinguishable in top-1 with five seeds: Hyper-Sym
is +0.61 points (−1.45 to +2.67).

The full E29 evaluation takes 43.67 s for Hyper-Sym and 10.86 s for TSA per
episode. Hyper-Sym's 34.90 s evaluation includes classification of all 500
queries against all 500 support images plus direct pair evaluation. TSA's
0.265 s includes prototype construction and query prediction. A comparison
of single-pair latency requires identical inputs and timing boundaries.
At K=10 in E8, the full method time was 8.82 s for Hyper-Sym and 10.94 s
for TSA, with Hyper-Sym scoring only 500 sampled query pairs.
Zero training time for
the baseline, ProtoNet, and VPG is expected because these methods do not
optimize support parameters.

The previous Cars manifest included a class with 24 images and therefore did
not satisfy the ≥25-image rule. E29 uses newly sampled eligible classes and
queries, so its values cannot be treated as paired differences from earlier
LOOCV CSVs. Pair accuracy in these tables is standardized using class-score
cosine; Hyper-Sym's direct pair accuracy (86.40%) is recorded separately and is
not mixed into that comparison. Per-domain results, configuration, and artifacts
are documented in [E29](experiments.md#e29-общая-классификационная-оценка-адаптеров-на-loocv-k10-классы-25).

## 6. Separate branch: fine-tuning the encoder plus methods, K=10

An additional LOOCV run used `--finetune`. For each fold and seed, `layer4` and the embedding head were unfrozen; training ran for up to 15 epochs with early stopping, and 20% of support images per class were reserved for internal validation. The listed head/adaptation was applied afterward. This protocol differs from the frozen-encoder main table and should not be mixed with it.

| Head after fine-tuning | Mean pair accuracy ± mean seed std | Train time per fold/seed | Peak allocated memory* |
|---|---:|---:|---:|
| Cosine (no additional head) | 0.8116 ± 0.0164 | 16.6 s | 944 MB |
| ProtoNet | 0.8552 ± 0.0152 | 16.6 s | 485 MB |
| Linear | 0.8141 ± 0.0149 | 16.6 s | 574 MB |
| RelationNet | 0.7236 ± 0.0230 | 16.7 s | 552 MB |
| RelationGCN | 0.8511 ± 0.0116 | 72.0 s | 1,170 MB |
| Nonspatial | 0.8088 ± 0.0140 | 30.5 s | 1,288 MB |
| Hyper-Pure | 0.8145 ± 0.0181 | 32.5 s | 1,259 MB |
| Hyper | 0.8280 ± 0.0177 | 32.4 s | 1,066 MB |
| **Hyper-Sym** | **0.8577 ± 0.0101** | 36.4 s | 1,078 MB |

*Peak memory is the maximum allocated PyTorch CUDA memory, not total process or device memory use.

Best combinations by target fold: ProtoNet on CUB, Dogs, Flowers, and NABirds; Hyper-Sym on Cars; RelationGCN on Aircraft. Fine-tuning improves some methods, but Hyper-Sym's mean is lower than its frozen-encoder K=10 result (0.8577 vs. 0.8663). Additional encoder training does not provide a universal gain. The previously mentioned unsuccessful end-to-end attempt was a separate experiment and is not included in these measurements or tables.

### Training-time correction

In `cross_validate.py`, total wall time already included encoder fine-tuning, but the separate `train_time_s` column previously omitted `finetune_encoder()` and could show `0.0` for a branch without an additional trainable head. Fine-tuning time is now added to the subsequent head/adaptation time. In the new CSV, all 54 `*_train_time_s_mean` values (9 methods × 6 folds) are nonzero. Wall time still includes the whole model stage. Inference time is not profiled separately for some custom models, so use `total_time_s_mean` to compare end-to-end cost.

## 7. Controlled comparison: dense RelationGCN at K=10

To test whether the earlier RelationGCN was simply more expressive, a separate `relationgcn-full` variant was added. It reconstructs the dense version from the saved old design: a vector of reference `layer3` features generates four full `256×256×3×3` kernels; each kernel mixes channels and operates over the entire spatial field. The invalid old `conv2d` call was replaced with mathematically equivalent grouped convolution, with a separate group per example. This is a controlled reconstruction of the old idea, not an exact copy of the unknown file used for historical CSVs.

The run used the same current source checkpoints and identical support/query samples as the K=10 table above: six folds, five seeds, 10 query images per class, and 15 adapter-training epochs. Mean pair accuracies:

| Fold | Dense `relationgcn-full` | Depthwise RelationGCN | Hyper-Sym |
|---|---:|---:|---:|
| CUB | 0.8731 ± 0.0132 | 0.8616 ± 0.0170 | **0.8869 ± 0.0220** |
| Cars | **0.8228 ± 0.0126** | 0.7617 ± 0.0217 | 0.8177 ± 0.0102 |
| Dogs | 0.8841 ± 0.0194 | 0.8519 ± 0.0116 | **0.9330 ± 0.0120** |
| Flowers | **0.9519 ± 0.0096** | 0.9274 ± 0.0084 | 0.9245 ± 0.0147 |
| NABirds | **0.8359 ± 0.0175** | 0.7986 ± 0.0259 | 0.8307 ± 0.0171 |
| Aircraft | **0.8453 ± 0.0139** | 0.7918 ± 0.0195 | 0.8047 ± 0.0224 |
| **Mean across folds** | **0.8689 ± 0.0144** | 0.8322 ± 0.0174 | 0.8663 ± 0.0164 |

In this controlled comparison, the dense variant beats depthwise RelationGCN on all six folds (by 3.67 percentage points on average) and slightly exceeds Hyper-Sym on average (by 0.26 points), although Hyper-Sym remains better on CUB and Dogs. Dense RelationGCN beats Hyper-Sym on Cars, Flowers, NABirds, and Aircraft. Thus the old RelationGCN likely benefited from greater capacity; the broad claim that “RelationGCN is better overall” is not supported.

This added capacity is expensive: its generator has about 153.4M parameters versus about 0.63M for the depthwise version. On an RTX 4070 SUPER, dense RelationGCN took about 311 seconds and 3.1 GB per fold/seed on average; depthwise took about 57 seconds and 0.75 GB at K=10. Five seeds and only 50 target classes are insufficient to establish the 0.26-point advantage over Hyper-Sym as statistically convincing.

The full table is saved in `results/final_relationgcn_full_k10.csv`. It can be reproduced with `--arches relationgcn-full` and the same K=10 parameters.

## 8. Result files and reproduction

The run-by-run register, including artifacts removed during cleanup and uncertainty about historical sweeps, is maintained in [`experiments.md`](experiments.md).

Final tables and fold-level metrics, including standard deviations, time, and peak memory:

- `results/final_loocv_k5.csv`
- `results/final_loocv_k10.csv`
- `results/final_loocv_k15.csv`
- `results/final_loocv_k10_finetune.csv`
- `results/final_protonet_k10.csv` (supporting corrected ProtoNet values)
- `results/final_relationgcn_full_k10.csv`

For K=10, corrected ProtoNet fields are in `final_loocv_k10.csv`; the previous ProtoNet column incorrectly duplicated the baseline. Superseded CSVs and logs have been removed from the working directory.

All Python commands were run from the project root through `.venv\Scripts\python.exe`. The main run can be reproduced as follows:

```powershell
foreach ($K in 5, 10, 15) {
  .\.venv\Scripts\python.exe -u scripts\cross_validate.py `
    --datasets cub,cars,dogs,flowers,nabirds,aircraft `
    --arches protonet,linear,relationnet,relationgcn,bnadapt,nonspatial,hyper-pure,hyper,cosclf,finetune,hyper-sym `
    --seeds 1,2,3,4,5 --K $K --M-per-class 10 `
    --neg-same-domain-ratio 0.5 --lr-side 3e-4 --adapt-epochs 5 `
    --feature-level l4 --n-kernels 2 --out-ch 16 `
    --output "results/final_loocv_k$K.csv"
}
```

The separate fine-tuning combination used the same datasets, seeds, and K=10, with default fine-tuning parameters and `--finetune`; its results are in `results/final_loocv_k10_finetune.csv`.

**Baseline encoder source.** In these runs, `cross_validate.py` loaded existing `baseline_loo_<fold>.pt` cache files rather than retraining six source encoders. Logs from the earlier main run show a 50 × 27 budget and checkpoint writes. The checkpoints themselves contain only `tower` and `head` weights, with no training configuration or metadata, so their complete provenance cannot be independently verified. Seeds in the new CSVs measure support/query sampling and adaptation variance with these fixed encoders; they are not five independent ResNet training runs. A fully fresh replication must bypass or remove these cache files with `--skip-baseline-cache` and rerun every fold and K.

## 9. Reliability of conclusions

The tables now agree on fold count, K, query-set size, and number of seeds; ProtoNet values and fine-tuning time have been corrected. They are more reliable than the original values in the old `loocv_k*.csv` files, but remain research results rather than definitive evidence of superiority:

1. Five seeds vary sampling and adaptation, but the encoder checkpoint is fixed; variability from training the source encoder was not measured.
2. Pair accuracy is based on a small number of random pairs per class rather than exhaustive pair enumeration, adding sampling noise.
3. Evaluation uses a fixed subset of 50 target classes per dataset. NABirds therefore uses only part of the available classes.
4. RelationGCN is our task-adapted architecture, not an exact paper reproduction; results from the earlier implementation must not be directly compared.
5. Baseline caches contain weights without full provenance. The strictest replication requires retraining the encoders.

### External evaluation and support size

Hyper-Sym uses the fixed layer4-to-layer4 configuration with ten
adaptation epochs. Accuracy@1 is primary. Class-profile pair accuracy
compares similarities between class-score vectors, and Hyper-Sym's
direct pair accuracy measures its own similarity function. The external
runs use locally sampled episodes on the benchmark datasets.

| Protocol | TSA | VPG-L3 | VPG-L4 | Hyper-Sym | ProtoNet |
|---|---:|---:|---:|---:|---:|
| Meta Omnium, K=1–5 | 82.36% | 82.00% | 81.39% | 73.52% | 80.18% |
| Meta Omnium, K=5 | 88.88% | 87.38% | 86.85% | 81.82% | 85.51% |
| Meta-Album Micro, two domains, K=5 | 76.20% | 71.32% | 75.61% | 73.59% | 74.78% |
| Meta-Album Micro, two domains, K=10 | 80.56% | 74.25% | 79.24% | 79.36% | 78.18% |
| Meta-Album Micro, two domains, K=20 | 84.25% | 76.41% | 81.64% | 82.84% | 80.29% |
| Meta-Album Micro, six domains, K=10 | 85.56% | 75.97% | 83.32% | 82.96% | 81.99% |
| Meta-Album Micro, six domains, K=20 | 89.28% | 79.41% | 85.98% | 87.45% | 84.48% |
| Meta-Album Micro, six domains, K=30 | 90.88% | 80.67% | 86.82% | 88.90% | 84.98% |

On Meta Omnium, Hyper-Sym trails TSA by 8.84 points [7.73, 9.95] in
variable-shot and 7.06 points [6.36, 7.76] in 5-shot. The smaller support
is consistent with limited data for pair adaptation. The LOOCV comparison
also changes domains, source training and the classification task size.
At LOOCV K=10, VPG-L4 achieves 50.00%, ten-epoch Hyper-Sym 45.96%, and TSA
62.13%. Hyper-Sym scores above VPG-L4 on class-profile pair accuracy
(84.50% versus 80.58%).

On six-domain Meta-Album Micro, Hyper-Sym gains 4.49 points [3.29, 5.69]
from K=10 to K=20 and 1.45 points [0.65, 2.26] from K=20 to K=30.
It ranks second at K=20 and K=30. At K=10, VPG-L4 leads Hyper-Sym by
0.36 points [−0.45, 1.16]. The TSA gaps are 2.60 [0.82, 4.38],
1.83 [0.29, 3.37] and 1.98 [0.19, 3.76] points. The estimated reduction
from K=10 to K=20 is 0.77 points [−1.26, 2.81], so the change in
accuracy@1 gap remains uncertain. On two domains, Hyper-Sym ranks fourth
at K=5 and second by mean accuracy@1 at K=10 and K=20.

Hyper-Sym ranks second on class-profile pair accuracy at all three K
values on the six domains (88.83%, 92.31% and 92.90%). The TSA gap narrows
by 1.03 points [0.23, 1.83] from K=10 to K=20. Hyper-Sym's direct pair
accuracy is 88.95%, 92.47% and 93.37%. External comparison intervals
use paired source seeds on fixed domains.

A follow-up is running on six domains, five source seeds and ten queries
per class. The classes, support and original five queries are preserved.
See [E35–E39](experiments.md) and the joined CSVs for
[LOOCV](results/loocv_resnet18_k10_classification_25plus_with_vpg_layers.csv),
[Meta Omnium](results/meta_omnium_final_with_vpg_layers.csv),
[two-domain Meta-Album Micro](results/meta_album_micro_support_with_vpg_layers.csv)
and [six-domain Meta-Album Micro](results/meta_album_micro_six_domains_with_vpg_layers.csv).

### Hyper-Sym ablations

E9–E34 covered alpha initialization, GAP/top-k pooling, learning-rate
schedules, epoch budgets, compact and multi-stage heads, generator
pretraining, spatial descriptors, prototype routing, class kernels,
support classification loss, score aggregation and scale, cross-stage
features, stride and residual blocks. A scale of 0.75 gained 0.21 points
[0.07, 0.35] on new seeds. Top-3 aggregation lost 0.67 accuracy points.
The auxiliary cross-entropy gain remained uncertain. Extending layer4
adaptation to 25 epochs gained 0.09 points [−1.26, 1.45] and lowered direct
pair accuracy by 0.72 points. Stride 2 accelerated layer3 evaluation, with
higher accuracy remaining on layer4. The main configuration uses layer4
for generation and application, ten epochs, GAP and scale 1. [Ablation log](experiments.md)

## 10. Related works

### Conditional generation of convolutional filters

- **Dynamic Filter Networks** — De Brabandere et al. introduce filters generated dynamically as a function of the input. This is the foundational idea closest to Hyper, where features from a reference image determine convolution kernels for processing the second image: [NeurIPS 2016 paper](https://papers.neurips.cc/paper_files/paper/2016/file/8bf1211fd4b7b94528899de0a43b9fb3-Paper.pdf).
- **HyperNetworks** — Ha, Dai, and Le describe one neural network generating parameters for another. This is a general source for hypernetworks, not a description of this project's specific architecture: [ICLR 2017 paper](https://openreview.net/pdf?id=rkpACe1lx).
- **Learning Instance and Task-Aware Dynamic Kernels for Few-Shot Learning** — Ma et al. use generated dynamic kernels in few-shot tasks. It is a close problem-level example, but their model forms instance- and task-aware kernels and differs from the Hyper variant used here: [arXiv:2112.03494](https://arxiv.org/abs/2112.03494).

### Pair comparison and few-shot learning

- **Learning to Compare: Relation Network for Few-Shot Learning** — Sung et al. train a deep function to compare example pairs. This is the source associated with the RelationNet baseline in the experiment tables; it is not an exact source for Hyper or RelationGCN: [CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Sung_Learning_to_Compare_CVPR_2018_paper.html).
- **Prototypical Networks for Few-shot Learning** — Snell, Swersky, and Zemel define the prototype baseline, representing each class by the center of its support examples in feature space: [NeurIPS 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/cb8da6767461f2812ae4290eac7cbc42-Abstract.html).
- **Few-Shot Learning with Graph Neural Networks** — Garcia and Bruna formulate few-shot inference as message passing over a support/query graph. This is relevant graph-based context, although the current RelationGCN adaptation does not build such a graph: [ICLR 2018](https://openreview.net/pdf?id=BJj6qGbRW).

### RelationGCN and adaptation scope

- **Few Shot Object Detection for SAR Images via Feature Enhancement and Dynamic Relationship Modeling** — Chen et al. introduce RelationGCN for few-shot detection in SAR images, combining support attention, support-guided query feature enhancement, and a graph-based relationship module. In this project, RelationGCN names an adaptation of that line of ideas for pairwise similarity on natural images. The current code uses local depthwise kernels and symmetric cosine comparison, rather than Faster R-CNN and the original graph module; it is therefore not a reproduction of the paper: [Remote Sensing, 2022, 14(15), 3669](https://www.mdpi.com/2072-4292/14/15/3669), [DOI: 10.3390/rs14153669](https://doi.org/10.3390/rs14153669).
- The RelationGCN paper cites **Semi-Supervised Classification with Graph Convolutional Networks** by Kipf and Welling for its base graph operator: [arXiv:1609.02907](https://arxiv.org/abs/1609.02907). That graph operator is not directly implemented in the current depthwise adapter.

### Encoder and datasets

- ResNet18 is based on **Deep Residual Learning for Image Recognition** by He et al., CVPR 2016: [CVF Open Access](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html).
- Datasets: [CUB-200-2011](https://authors.library.caltech.edu/records/cvm3y-5hh21/files/CUB_200_2011.pdf) (Wah et al., 2011); [Stanford Cars](https://www.cs.princeton.edu/~jiadeng/paper/KrauseStarkDengFei-Fei_3DRR13.pdf) (Krause et al., 2013); [Stanford Dogs](https://people.csail.mit.edu/khosla/papers/fgvc2011.pdf) (Khosla et al., 2011); [Oxford Flowers 102](https://www.robots.ox.ac.uk/~vgg/publications/2008/Nilsback08/nilsback08.pdf) (Nilsback & Zisserman, 2008); [NABirds](https://openaccess.thecvf.com/content_cvpr_2015/html/Horn_Building_a_Bird_2015_CVPR_paper.html) (Van Horn et al., CVPR 2015); [FGVC-Aircraft](https://arxiv.org/abs/1306.5151) (Maji et al., 2013).

These citations identify related ideas and the sources of baseline methods. They do not imply that the project variants exactly reproduce the original architectures or protocols.

**Proto-Routed Hyper-Sym (PR-Hyper)** selects the nearest support class prototype for the first image. The kernel generated from that class’s first support example is applied to the second image, and the two comparison directions are averaged. In E18, using the same episodes as E11, PR-Hyper achieved mean pair accuracy 0.8173 (seed-level 95% CI 0.8049–0.8297), below Hyper-Sym (0.8680) but above the prototype-ranking control (0.7045). Top-1 was also recorded in E18: 0.3681 for PR-Hyper, 0.4615 for Hyper-Sym, and 0.4049 for the prototype router. E29 later evaluated the main methods using top-1 on newly sampled eligible splits but did not include PR-Hyper, so these values cannot be compared as paired differences. E18 does not support an improvement from the hybrid. See [experiments.md](experiments.md#e18-proto-routed-hyper-sym) for domain-level results and protocol. Related methods include [ProtoNet](https://arxiv.org/abs/1703.05175), [instance- and task-aware dynamic kernels](https://arxiv.org/abs/2112.03494), and [support-generated kernels for segmentation in DPCN](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_Dynamic_Prototype_Convolution_Network_for_Few-Shot_Semantic_Segmentation_CVPR_2022_paper.html).
