# Hyper-Sym: dynamic kernels for cross-domain few-shot comparison

[Русская версия](description.md)

## Architecture and adaptation

Hyper-Sym compares images from novel classes when transferring between domains. A frozen ResNet-18 computes maps for both images. The generator takes the global average of the reference image's `layer4` map and produces two banks of 3×3 kernels with 16 output channels each. The kernels operate on the second image's `layer4` map. After batch normalization, GELU and global average pooling, an MLP maps the concatenated responses to the directional score `h(a→b)`.

Hyper scores one direction. Hyper-Sym computes `cos(e(a), e(b)) + α · (h(a→b) + h(b→a)) / 2`, where `e` is the output of the shared encoder and its embedding head. The trainable coefficient `α` starts at 0.1. To classify a query, the model averages its similarity scores against all support examples of each class.

The generator, dynamic head and `α` adapt on labeled support pairs. Positive pairs contain images from the same class and negative pairs contain images from different classes. The main runs use ten epochs of AdamW at a constant learning rate of 0.0003. The number of updates per epoch grows with K. External runs cap positive pairs at 250 per class. Queries are evaluated after adaptation.

## Metrics and evaluation references

The primary metric is **accuracy@1**, the fraction of query images for which the highest-scoring class is correct. The Meta Omnium paper specifies top-1 accuracy in its *Evaluation Metrics* section. The Meta-Album paper and the TSA supplement compare few-shot methods using mean accuracy with 95% confidence intervals. [Meta Omnium, Section 3.4](https://openaccess.thecvf.com/content/CVPR2023/papers/Bohdal_Meta_Omnium_A_Benchmark_for_General-Purpose_Learning-to-Learn_CVPR_2023_paper.pdf) · [Meta-Album, Section 3.2 and Figure 2](https://meta-album.github.io/paper/Meta-Album.pdf#page=8) · [TSA supplement, Section 1](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Li_Cross-Domain_Few-Shot_Learning_CVPR_2022_supplemental.pdf#page=1)

**How this project computes intervals.** The TSA supplement estimates the mean across 600 episodes per dataset. The Meta-Album paper computes intervals across all test episodes from three runs. Our 95% Student's t intervals use one mean per seed: episodes are averaged within each domain, and domains are then weighted equally. For a method comparison, we first compute the difference on matched episodes within each seed, then compute the paired interval across seed-level differences. The tables show means with interval bounds in square brackets, in percent. [Project protocols](benchmark_protocols.md) · [External benchmark summarizer](scripts/analysis/summarize_benchmark_csv.py)

**Pair accuracy** is a secondary diagnostic. It measures how often a same-class pair has higher class-profile similarity than a different-class pair. Direct ranking with Hyper-Sym's Siamese head is reported separately. Within each protocol, methods share the source checkpoint and evaluation episodes.

## LOOCV

The six folds are CUB, Cars, Dogs, Flowers, NABirds and Aircraft. Each fold uses an encoder trained on the other five domains, with a common budget of 50 classes and 27 images per class per source domain. The final comparison uses 50 target classes with at least 25 images each, K=10 and ten queries per class. Five seeds vary support/query sampling and adaptation with the source weights fixed. The main adapters come from E29, ten-epoch Hyper-Sym from E31, and VPG-L4 from E38. The three runs share splits and weights.

| Method | Accuracy@1 | Pair accuracy |
|---|---:|---:|
| TSA | **62.13 [61.51–62.75]** | **89.62 [88.82–90.41]** |
| Cosine classifier | 50.69 [50.03–51.34] | 83.93 [83.45–84.41] |
| VPG-L4 | 50.00 [49.51–50.49] | 80.58 [79.94–81.23] |
| Linear classifier | 47.59 [46.83–48.35] | 82.30 [81.96–82.64] |
| ProtoNet | 47.25 [47.00–47.50] | 79.66 [79.03–80.28] |
| Hyper-Sym | 45.96 [45.41–46.51] | 84.50 [83.75–85.26] |
| RelationNet | 45.57 [44.91–46.23] | 76.97 [76.07–77.88] |
| RelationGCN dense | 43.49 [42.64–44.35] | 85.30 [84.90–85.71] |
| RelationGCN depthwise | 39.00 [37.72–40.28] | 81.19 [80.15–82.23] |
| VPG-L3 | 32.23 [30.78–33.68] | 64.50 [63.63–65.37] |
| Siamese baseline | 31.02 [30.26–31.78] | 70.70 [70.18–71.21] |
| Prototype router¹ | 40.49 [39.83–41.14] | — |
| Proto-Routed Hyper-Sym¹ | 36.81 [35.94–37.69] | — |
| Class-kernel Hyper-Sym¹ | 28.03 [25.88–30.18] | — |

¹ Completed E18–E19 checks use a separate K=10 split with at least 30 images per class. PR-Hyper selects the nearest class prototype from the image features and uses a precomputed kernel from that class's first support example. The class-kernel variant scores every class. Hyper-Sym scored 46.15 [45.79–46.51] accuracy@1 in their control run. A dash indicates that the common pair metric is unavailable for that protocol.

Hyper-Sym's direct pair accuracy is 86.98% [86.55–87.40]. [Fold summary with CIs](results/preliminary_loocv_summary.md) · [E29 results with VPG-L4](results/loocv_resnet18_k10_classification_25plus_with_vpg_layers.csv) · [Separate checks E18–E19](experiments.md#e18-proto-routed-hyper-sym)

**What RelationGCN refers to.** The project has two adapters inspired by support-guided feature enhancement in the SAR detector of Chen et al. (2022). Both enhance `layer3` maps with reference-conditioned kernels. The depthwise variant uses local, position-specific kernels that process channels separately. The dense variant uses four full channel-mixing kernels. The historical variant refers to the first pair-only LOOCV runs preceding the corrected E1–E2 runs. The exact source file for those early runs has not been established. E6 introduced the dense adapter as a reconstruction of the earlier channel-mixing design. The table reports both implementations from the shared E29 classification evaluation. [Run history](experiments.md#e6-dense-versus-depthwise-relationgcn-style-adapter-k10)

## Meta Omnium

The four OOD domains are PlantVillage, RESISC, 73 Sports and Textures. Five source seeds provide different source weights. Each domain and setting uses 600 episodes with five classes and five queries per class. Each cell shows **accuracy@1 / pair accuracy**.

| Method | Variable K=1–5 | K=5 |
|---|---:|---:|
| TSA | **82.36 [82.09–82.62] / 90.53 [90.37–90.69]** | **88.88 [88.63–89.13] / 93.99 [93.84–94.13]** |
| VPG-L3 | 82.00 [81.71–82.28] / 88.17 [87.99–88.36] | 87.38 [87.11–87.65] / 90.24 [90.05–90.42] |
| VPG-L4 | 81.39 [80.90–81.87] / 87.84 [87.02–88.66] | 86.85 [86.32–87.38] / 89.67 [88.84–90.50] |
| ProtoNet | 80.18 [79.49–80.88] / 86.87 [85.95–87.79] | 85.51 [84.77–86.24] / 88.55 [87.60–89.50] |
| Linear classifier | 80.20 [79.66–80.73] / 88.92 [88.39–89.45] | 85.21 [84.61–85.81] / 90.90 [90.31–91.48] |
| Cosine classifier | 78.31 [77.79–78.83] / 89.02 [88.67–89.38] | 83.55 [82.83–84.27] / 91.22 [90.82–91.61] |
| Hyper-Sym | 73.52 [72.43–74.61] / 81.69 [80.84–82.54] | 81.82 [81.19–82.45] / 85.35 [84.71–85.99] |
| Siamese baseline | 71.33 [70.50–72.15] / 80.53 [79.25–81.82] | 75.20 [74.25–76.16] / 81.93 [80.55–83.31] |

Hyper-Sym trails TSA by 8.84 points [7.73, 9.95] in variable-shot and 7.06 points [6.36, 7.76] at K=5. Small support sets can limit pair adaptation: K=1 provides no positive support pairs. The comparison with LOOCV also changes domains, source training and task size. [Combined results and CIs](results/meta_omnium_final_with_vpg_layers_summary.csv)

## Meta-Album Micro

The six domains are Danish Fungi, Textures-ALOT, WHOI Plankton, Stanford Dogs, RSI-CB and Stanford 40 Actions. At K=10/20/30, the table uses the latest completed six-domain run with VPG from E38. K=5 is available on Danish Fungi and Textures-ALOT from E36. Both use five classes, five queries per class and three source seeds. Each run uses identical classes and queries across K, with nested support sets. Each cell shows **accuracy@1 / pair accuracy**.

| Method | K=5, 2 domains | K=10, 6 domains | K=20, 6 domains | K=30, 6 domains |
|---|---:|---:|---:|---:|
| TSA | **76.20 [75.65–76.75] / 84.37 [83.48–85.26]** | **85.56 [85.24–85.88] / 91.11 [90.52–91.69]** | **89.28 [88.52–90.03] / 93.55 [93.42–93.68]** | **90.88 [90.05–91.71] / 94.56 [94.24–94.89]** |
| Hyper-Sym | 73.59 [72.73–74.44] / 80.32 [77.46–83.18] | 82.96 [81.49–84.43] / 88.83 [87.71–89.96] | 87.45 [86.53–88.36] / 92.31 [91.43–93.19] | 88.90 [87.54–90.26] / 92.90 [91.75–94.04] |
| VPG-L4 | 75.61 [74.98–76.24] / 82.71 [80.68–84.75] | 83.32 [81.40–85.23] / 87.18 [85.07–89.29] | 85.98 [84.33–87.63] / 88.17 [86.22–90.13] | 86.82 [85.28–88.36] / 88.51 [86.28–90.74] |
| ProtoNet | 74.78 [73.97–75.59] / 82.11 [79.89–84.34] | 81.99 [79.75–84.23] / 86.46 [84.27–88.66] | 84.48 [82.78–86.19] / 87.11 [84.90–89.32] | 84.98 [83.73–86.24] / 87.38 [84.98–89.78] |
| VPG-L3 | 71.32 [70.79–71.84] / 79.30 [78.80–79.79] | 75.97 [75.29–76.65] / 80.29 [79.83–80.74] | 79.41 [78.12–80.69] / 81.68 [81.09–82.27] | 80.67 [80.04–81.30] / 82.13 [81.34–82.91] |
| Siamese baseline¹ | 70.59 [68.84–72.33] / 78.10 [71.99–84.22] | — | — | — |

¹ The Siamese baseline was evaluated on both E36 domains at all three K values. It scored **73.19 [70.65–75.73] / 78.91 [73.09–84.72]** at K=10 and **74.67 [72.46–76.88] / 79.51 [73.83–85.19]** at K=20. The dashes mark the six-domain run, which did not include this method. [E36 summary](results/meta_album_micro_support_with_vpg_layers_summary.csv)

The accuracy@1 gaps to TSA are 2.60 [0.82–4.38], 1.83 [0.29–3.37] and 1.98 [0.19–3.76] points at K=10/20/30, respectively. E39 is evaluating ten queries and five source seeds. [Six-domain results with CIs](results/meta_album_micro_six_domains_with_vpg_layers_summary.csv) · [Two-domain results with CIs](results/meta_album_micro_support_with_vpg_layers_summary.csv)

The change varies across domains. From K=10 to K=30 the mean accuracy@1 gap on Stanford Dogs shrank from 2.05 [−1.24, 5.34] to 0.21 [−1.14, 1.57] points, while on Danish Fungi it grew from 2.35 [−4.13, 8.82] to 4.00 [−1.52, 9.52] points. Both models approach 100% on Textures-ALOT.

## Conclusions

**On LOOCV, Hyper-Sym ranks pairs more effectively than it selects a class.** On matched episodes, it ranks third of 11 methods on class-profile pair accuracy and sixth on accuracy@1. It beats VPG-L4, the cosine classifier and ProtoNet on the pair metric, while all three achieve higher accuracy@1. Images of the same class can have similar score profiles even when both assign their highest score to the wrong class. Among 50 classes, a single such competitor is enough to cause a top-1 error. One possible explanation is that the pairwise loss trains the model to separate same-class from different-class pairs, while classification also depends on how well the averaged scores compare across classes. The dynamic head still helps classification. In E22, including its contribution raised accuracy@1 by 15.41 points [14.47, 16.34] over the cosine component of the same model. [E22 diagnostic](experiments.md#e22-диагностика-вклада-динамической-головы-hyper-sym)

**Absolute accuracy@1 is higher on the external five-way tasks, and relative performance depends on the protocol.** Hyper-Sym ranks near the bottom on Meta Omnium with small support sets. On six-domain Meta-Album Micro, its accuracy@1 rises from 82.96% [81.49–84.43] to 88.90% [87.54–90.26] as K increases from 10 to 30. At K=20 and K=30 it ranks second behind TSA, ahead of VPG and ProtoNet. LOOCV and the external runs differ in class count, domains and source training. The effect of support is clearer within Meta-Album, where classes and queries are matched across K.

**The pair-ranking gap to TSA narrows from K=10 to K=20.** The reduction is 1.03 points [0.23, 1.83]. For accuracy@1 the estimated reduction is 0.77 points [−1.26, 2.81]. At K=30 both models become more accurate, while the mean gap to TSA stops narrowing. Larger support improves Hyper-Sym, and whether it can close the accuracy@1 gap remains open.

## Inference time and episode cost

The table below describes historical runs. A separate post-optimization comparison uses matched episodes and an independent feature cache for each method. It records adaptation and evaluation time and peak allocated and reserved CUDA memory per episode. [Profiling protocol and launcher](benchmark_protocols.md#dedicated-runtime-and-memory-measurement)

Measurements are from an RTX 4070 SUPER. Cells show seconds per episode as mean [95% CI across seeds]. LOOCV scores 500 queries at K=10 and records a separate interval after adaptation. Feature preparation depends on the method and cache state. For Hyper-Sym this interval also includes pair metrics and predates the E37 optimization. The external CSVs record the full time spent in each method, including support adaptation and metric computation. Those results have separate columns.

| Method | LOOCV post-adaptation evaluation | LOOCV full method time | Meta Omnium K=5 full method time | Meta-Album Micro K=20 full method time |
|---|---:|---:|---:|---:|
| TSA | 0.265 [0.264–0.265] | 10.86 [10.83–10.89] | 0.681 [0.674–0.688] | 2.32 [2.30–2.34] |
| Hyper-Sym | 34.84 [34.82–34.87] | 52.53 [52.46–52.60] | 1.21 [1.21–1.22] | 7.72 [7.71–7.72] |
| VPG-L3 | 1.75 [1.73–1.77] | 1.75 [1.73–1.77] | 0.015 [0.015–0.015] | 0.050 [0.050–0.051] |
| VPG-L4 | 1.81 [1.76–1.86] | 1.82 [1.76–1.87] | 0.017 [0.017–0.017] | 0.017 [0.017–0.018] |
| ProtoNet | 0.010 [0.007–0.014] | 0.013 [0.009–0.016] | 0.002 [0.002–0.002] | 0.036 [0.035–0.037] |
| Linear classifier | 0.00008 [0.00007–0.00009] | 0.024 [0.020–0.028] | 0.008 [0.008–0.008] | — |
| Cosine classifier | 0.00021 [0.00018–0.00024] | 0.032 [0.030–0.034] | 0.011 [0.011–0.011] | — |
| Siamese baseline | 0.463 [0.430–0.496] | 0.465 [0.432–0.499] | 0.017 [0.017–0.017] | — |
| RelationNet | 0.024 [0.022–0.026] | 0.917 [0.900–0.934] | — | — |
| RelationGCN dense | 63.14 [62.97–63.31] | 184.81 [184.56–185.07] | — | — |
| RelationGCN depthwise | 80.59 [80.55–80.64] | 110.33 [110.28–110.38] | — | — |
| Prototype router¹ | — | 0.469 [0.428–0.511] | — | — |
| Proto-Routed Hyper-Sym¹ | — | 19.70 [19.59–19.80] | — | — |
| Class-kernel Hyper-Sym¹ | — | 21.30 [21.19–21.42] | — | — |

¹ Separate E18–E19 runs. These runs did not record an inference-phase measurement. A dash in an external benchmark column marks a method absent from that run.

Hyper-Sym is faster than both RelationGCN variants in the measured LOOCV evaluation phase. TSA and the simpler classifiers are faster than Hyper-Sym. At K=20 on Meta-Album Micro, the full Hyper-Sym episode also takes longer than TSA. The separate measurement of optimized inference on cached features appears below. [LOOCV](results/loocv_resnet18_k10_classification_25plus_with_vpg_layers.csv) · [Meta Omnium](results/meta_omnium_final_with_vpg_layers.csv) · [Meta-Album Micro](results/meta_album_micro_six_domains_with_vpg_layers.csv)

## Hyper-Sym checks and limitations

Experiments covered alpha initialization, pooling, learning-rate schedules, epoch count, layer choices, added convolutions, prototype routing, auxiliary classification loss and score aggregation. A scale of 0.75 gained 0.21 [0.07–0.35] accuracy points on new seeds. Stride 2 accelerated the layer3 variant. Extending layer4 to 25 epochs gained 0.09 points [−1.26, 1.45] and lowered direct pair accuracy. The main configuration retains layer4 for generation and application, ten epochs and scale 1. [Experiment log](experiments.md)

Averaging only the top three support scores lowered accuracy@1. Auxiliary classification loss gave no reliable gain and made adaptation about 2.5 times slower. The main recipe therefore averages scores across all support examples and keeps pairwise adaptation. [E27–E28](experiments.md#e27-агрегация-top-3-оценок-support-для-hyper-sym)

The external runner batches applications of the generated kernels to cached features. In E37 at K=30, scoring 25 queries after adaptation dropped from 446 to 6.5 ms, with identical predictions on the checked episodes. Adaptation took 9.5 s in the same timing check. These measurements distinguish inference from total episode time. [E37 timings](experiments.md#e37-hyper-sym-до-k30-на-шести-доменах-meta-album-micro)

Paired intervals reflect variation across seeds on fixed domains. LOOCV seeds vary splits and adaptation. External seeds vary source training on shared evaluation episodes. Class-profile pair accuracy samples up to five positive and five negative query pairs per class. External runs use locally sampled episodes on the benchmark datasets, so their scores describe an independent evaluation. [Protocols and reproduction](benchmark_protocols.md)

## Related work

### Dynamic filters and hypernetworks

- **Dynamic Filter Networks** (De Brabandere et al., 2016) generates convolutional filters from input data. In Hyper-Sym, one image conditions filters applied to the other image's feature map. [NeurIPS 2016](https://papers.neurips.cc/paper_files/paper/2016/file/8bf1211fd4b7b94528899de0a43b9fb3-Paper.pdf)
- **HyperNetworks** (Ha, Dai and Le, 2017) describes the general principle of one network generating the parameters of another. The project applies that principle to the convolutional comparison head. [ICLR 2017](https://openreview.net/pdf?id=rkpACe1lx)
- **Learning Instance and Task-Aware Dynamic Kernels for Few-Shot Learning** (Ma et al.) uses instance- and task-conditioned kernels. **Dynamic Prototype Convolution Network** generates kernels from support for segmentation. These papers provide context for the class-kernel and prototype-routed variants. [Dynamic kernels](https://arxiv.org/abs/2112.03494) · [DPCN, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_Dynamic_Prototype_Convolution_Network_for_Few-Shot_Semantic_Segmentation_CVPR_2022_paper.html)

### Few-shot classification and adaptation

- **ProtoNet** represents each class by the mean of its support embeddings. **RelationNet** learns a feature comparison function. These papers are the sources for two baselines in the tables. [ProtoNet, NeurIPS 2017](https://arxiv.org/abs/1703.05175) · [RelationNet, CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Sung_Learning_to_Compare_CVPR_2018_paper.html)
- **RelationGCN** (Chen et al., 2022) addresses few-shot object detection in SAR imagery using support attention, query feature enhancement and a graph-based relationship module. Our adapters use the enhancement idea and score pairs with symmetric similarity. Garcia and Bruna and Kipf and Welling provide context for the graph component of the original method. [RelationGCN](https://doi.org/10.3390/rs14153669) · [Few-Shot GNN](https://openreview.net/pdf?id=BJj6qGbRW) · [GCN](https://arxiv.org/abs/1609.02907)
- **TSA** (Li et al., 2022) trains task-specific adapters on support while keeping source weights fixed. The comparison uses adapters at multiple ResNet stages and a feature transformation before classification. TSA is the main accuracy@1 reference. [CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Li_Cross-Domain_Few-Shot_Learning_With_Task-Specific_Adapters_CVPR_2022_paper.pdf)
- **Variational Patch Gating** uses local patch tokens and a global CLS token from DINO ViT for training-free classification. VPG-L3 and VPG-L4 port local scoring to cells of the corresponding ResNet-18 feature map and use its global average in place of CLS. The layer comparison applies to these ports. [VPG, ECCV 2026](https://link.springer.com/chapter/10.1007/978-3-032-37035-8_12)

### Encoder and datasets

The shared encoder uses ResNet-18. External evaluations use OOD splits from Meta Omnium and compact Meta-Album Micro datasets. [ResNet, CVPR 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html) · [Meta Omnium, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Bohdal_Meta_Omnium_A_Benchmark_for_General-Purpose_Learning-to-Learn_CVPR_2023_paper.pdf) · [Meta-Album, NeurIPS 2022](https://meta-album.github.io/paper/Meta-Album.pdf)

Sources for the LOOCV domains: [CUB-200-2011](https://authors.library.caltech.edu/records/cvm3y-5hh21/files/CUB_200_2011.pdf), [Stanford Cars](https://www.cs.princeton.edu/~jiadeng/paper/KrauseStarkDengFei-Fei_3DRR13.pdf), [Stanford Dogs](https://people.csail.mit.edu/khosla/papers/fgvc2011.pdf), [Oxford Flowers 102](https://www.robots.ox.ac.uk/~vgg/publications/2008/Nilsback08/nilsback08.pdf), [NABirds](https://openaccess.thecvf.com/content_cvpr_2015/html/Horn_Building_a_Bird_2015_CVPR_paper.html), [FGVC-Aircraft](https://arxiv.org/abs/1306.5151).
