# Hyper-Sym: dynamic kernels for cross-domain few-shot comparison

[Русская версия](description.md)

## Architecture and adaptation

Hyper-Sym compares images from novel classes when transferring between domains. A frozen ResNet-18 computes maps for both images. The generator takes the global average of the reference image's `layer4` map and produces two banks of 3×3 kernels with 16 output channels each. The kernels operate on the second image's `layer4` map. After batch normalization, GELU and global average pooling, an MLP maps the concatenated responses to the directional score `h(a→b)`.

Hyper scores one direction. Hyper-Sym computes `cos(e(a), e(b)) + α · (h(a→b) + h(b→a)) / 2`, where `e` is the output of the shared encoder and its embedding head. The trainable coefficient `α` starts at 0.1. To classify a query, the model averages its similarity scores against all support examples of each class.

The generator, dynamic head and `α` adapt on labeled support pairs. Positive pairs contain images from the same class and negative pairs contain images from different classes. The main runs use ten epochs of AdamW at a constant learning rate of 0.0003. The number of updates per epoch grows with K. External runs cap positive pairs at 250 per class. Queries are evaluated after adaptation.

## How the methods are compared

1. **Source training.** The ResNet-18 encoder and its Siamese embedding head are trained on the source domains to distinguish same-class from different-class pairs. Methods start from the same checkpoint for a given fold and source seed. The source encoder weights are frozen during transfer.
2. **Target adaptation.** Every method receives the same labeled support set with K images per class. Hyper-Sym, RelationNet and both RelationGCN variants train their heads or adapters on support pairs. TSA updates its added adapters and pre-classifier feature transformation. The linear and cosine classifiers fit a head on the support features. ProtoNet builds class prototypes, VPG matches local and global features, and the Siamese baseline averages cosine similarity against the support examples of each class. The last three approaches make no weight updates on the target domain.
3. **Evaluation.** Each method produces one score per class for every image in the shared query set. Query labels are used only to compute metrics. For class-profile pair accuracy, all methods use the same positive and negative query pairs within an episode.

## Metrics and evaluation references

The primary metric is **accuracy@1**, the fraction of query images for which the highest-scoring class is correct. The Meta Omnium paper specifies top-1 accuracy in its *Evaluation Metrics* section. The Meta-Album paper and the TSA supplement compare few-shot methods using mean accuracy with 95% confidence intervals. [Meta Omnium, Section 3.4](https://openaccess.thecvf.com/content/CVPR2023/papers/Bohdal_Meta_Omnium_A_Benchmark_for_General-Purpose_Learning-to-Learn_CVPR_2023_paper.pdf) · [Meta-Album, Section 3.2 and Figure 2](https://meta-album.github.io/paper/Meta-Album.pdf#page=8) · [TSA supplement, Section 1](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Li_Cross-Domain_Few-Shot_Learning_CVPR_2022_supplemental.pdf#page=1)

**How this project computes intervals.** The TSA supplement estimates the mean across 600 episodes per dataset. The Meta-Album paper computes intervals across all test episodes from three runs. Our 95% Student's t intervals use one mean per seed: episodes are averaged within each domain, and domains are then weighted equally. For a method comparison, we first compute the difference on matched episodes within each seed, then compute the paired interval across seed-level differences. The tables show means with interval bounds in square brackets, in percent. [Project protocols](benchmark_protocols.md) · [External benchmark summarizer](scripts/analysis/summarize_benchmark_csv.py)

**Pair accuracy** is a secondary diagnostic. It measures how often a same-class pair has higher class-profile similarity than a different-class pair. Direct ranking with Hyper-Sym's Siamese head is reported separately.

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

The six domains are Danish Fungi, Textures-ALOT, WHOI Plankton, Stanford Dogs, RSI-CB and Stanford 40 Actions. K=10/20/30 uses E39 with ten queries per class and five source seeds. The K=5 column comes from the two-domain E36 run with five queries and three seeds. Both runs use five classes and nested supports. Classes and queries are matched across K within each run. Each cell shows **accuracy@1 / pair accuracy**.

| Method | K=5, 2 domains | K=10, 6 domains | K=20, 6 domains | K=30, 6 domains |
|---|---:|---:|---:|---:|
| TSA | **76.20 [75.65–76.75] / 84.37 [83.48–85.26]** | **85.71 [85.51–85.91] / 90.78 [90.57–90.98]** | **89.43 [89.21–89.65] / 93.33 [93.29–93.38]** | **90.92 [90.72–91.13] / 94.37 [94.29–94.45]** |
| Hyper-Sym | 73.59 [72.73–74.44] / 80.32 [77.46–83.18] | 82.72 [81.93–83.52] / 88.20 [87.25–89.14] | 87.39 [86.96–87.82] / 91.74 [91.29–92.19] | 88.83 [88.38–89.27] / 92.30 [91.83–92.76] |
| VPG-L4 | 75.61 [74.98–76.24] / 82.71 [80.68–84.75] | 83.05 [82.15–83.94] / 86.36 [85.39–87.32] | 85.67 [84.86–86.48] / 87.35 [86.47–88.22] | 86.49 [85.56–87.42] / 87.67 [86.77–88.57] |
| ProtoNet | 74.78 [73.97–75.59] / 82.11 [79.89–84.34] | 81.94 [81.07–82.80] / 85.54 [84.38–86.70] | 84.24 [83.40–85.08] / 86.38 [85.37–87.38] | 84.84 [83.94–85.73] / 86.58 [85.57–87.59] |
| VPG-L3 | 71.32 [70.79–71.84] / 79.30 [78.80–79.79] | 75.91 [75.71–76.12] / 80.83 [80.48–81.18] | 79.56 [79.09–80.03] / 82.14 [81.66–82.61] | 80.68 [80.30–81.06] / 82.57 [82.01–83.12] |
| Siamese baseline¹ | 70.59 [68.84–72.33] / 78.10 [71.99–84.22] | 72.22 [70.59–73.85] / 79.30 [77.62–80.99] | 74.47 [72.63–76.30] / 80.01 [78.44–81.59] | 75.06 [73.36–76.76] / 80.24 [78.64–81.84] |

¹ The Siamese baseline was evaluated on both E36 domains at all three K values. It scored **73.19 [70.65–75.73] / 78.91 [73.09–84.72]** at K=10 and **74.67 [72.46–76.88] / 79.51 [73.83–85.19]** at K=20. The six-domain values come from a separate evaluation on the same E39 episodes with ten queries. [E36 summary](results/meta_album_micro_support_with_vpg_layers_summary.csv)

TSA leads Hyper-Sym by 2.99 [2.05–3.93], 2.04 [1.55–2.53] and 2.09 [1.61–2.58] accuracy points at K=10/20/30. On matched seeds 1–3, the intervals for the change in the TSA − Hyper-Sym gap between five and ten queries include zero at each K. At K=30 the gap is near zero on Textures-ALOT and reaches 5.27 points [4.01–6.54] on Stanford 40 Actions. [E39 per-domain results with CIs](results/meta_album_micro_six_domains_q10_with_baseline_summary.csv) · [Five-query run](results/meta_album_micro_six_domains_with_vpg_layers_summary.csv)

## Conclusions

**On LOOCV, Hyper-Sym ranks pairs more effectively than it selects a class.** On matched episodes, it ranks third of 11 methods on class-profile pair accuracy and sixth on accuracy@1. It beats VPG-L4, the cosine classifier and ProtoNet on the pair metric, while all three achieve higher accuracy@1. Images of the same class can have similar score profiles even when both assign their highest score to the wrong class. Among 50 classes, a single such competitor is enough to cause a top-1 error. One possible explanation is that the pairwise loss trains the model to separate same-class from different-class pairs, while classification also depends on how well the averaged scores compare across classes. The dynamic head still helps classification. In E22, including its contribution raised accuracy@1 by 15.41 points [14.47, 16.34] over the cosine component of the same model. [E22 diagnostic](experiments.md#e22-диагностика-вклада-динамической-головы-hyper-sym)

**Absolute accuracy@1 is higher on the external five-way tasks, and relative performance depends on the protocol.** Hyper-Sym ranks near the bottom on Meta Omnium with small support sets. On six-domain Meta-Album Micro, its accuracy@1 rises from 82.72% [81.93–83.52] to 88.83% [88.38–89.27] as K increases from 10 to 30. At K=20 and K=30 it ranks second behind TSA, ahead of VPG and ProtoNet. LOOCV and the external runs differ in class count, domains and source training. The effect of support is clearer within Meta-Album, where classes and queries are matched across K.

**The gap to TSA narrows on both metrics from K=10 to K=20.** It shrinks by 0.95 accuracy points [0.21, 1.69] and 0.98 points [0.50, 1.47] on class-profile pair accuracy. From K=20 to K=30, Hyper-Sym gains another 1.44 accuracy points [1.10, 1.78], while the accuracy@1 gap remains broadly unchanged and the pair-accuracy gap widens by 0.48 points [0.26, 0.69].

## Inference time and GPU memory

E40 profiles the optimized implementation separately on an RTX 4070 SUPER. The table shows K=20, four episodes each on Danish Fungi and Textures-ALOT, 50 queries per episode and one source seed. Time is averaged and memory is the maximum over those eight episodes. The full CSV also includes K=10 and K=30. [Protocol](benchmark_protocols.md#dedicated-runtime-and-memory-measurement) · [Full E40 measurements](results/meta_album_micro_runtime.csv)

| Method | Adaptation, s | Inference, ms | Full method, s | Allocated / reserved, MiB |
|---|---:|---:|---:|---:|
| TSA | 2.192 | 40.35 | 2.329 | 1440 / 1672 |
| Hyper-Sym | 7.624 | 8.55 | 7.734 | 384 / 566 |
| VPG-L4 | 0.000 | 72.34 | 0.074 | 283 / 406 |
| ProtoNet | 0.000 | 46.02 | 0.047 | 277 / 400 |
| VPG-L3 | 0.000 | 72.41 | 0.074 | 295 / 400 |
| Siamese baseline | 0.000 | 48.43 | 0.050 | 277 / 400 |
| Linear classifier | 0.006 | 0.07 | 0.053 | 277 / 400 |
| Cosine classifier | 0.009 | 0.18 | 0.055 | 277 / 400 |
| RelationNet | 0.041 | 1.48 | 0.090 | 277 / 404 |
| RelationGCN dense | 5.388 | 1113.79 | 7.054 | 3610 / 4306 |
| RelationGCN depthwise | 1.287 | 1590.87 | 2.929 | 811 / 1196 |

At K=20 Hyper-Sym peaks at **384 MiB** of allocated CUDA memory versus **1,440 MiB** for TSA, while a full episode takes **7.73 s versus 2.33 s**. Hyper-Sym's inference phase takes 8.55 ms on already extracted features. TSA's inference phase includes the adapted encoder pass. For the linear and cosine heads, feature preparation is included in full method time. Use the full method column to compare overall latency. The CUDA figures are process-level counters. Windows shared GPU memory was outside this measurement.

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
