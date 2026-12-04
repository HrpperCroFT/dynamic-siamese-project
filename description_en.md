# Hyper-Sym: dynamic kernels for cross-domain few-shot comparison

[Русская версия](description.md)

Hyper-Sym compares images from novel classes. A frozen ResNet-18 extracts features from both images. The generator takes pooled `layer4` features from one image and produces kernels for convolutions on the other image's `layer4` map. The model averages the two directional scores and adds cosine similarity. The generator and head adapt on labeled support pairs for ten epochs. To classify a query, the model averages its similarity scores against the support examples of each class.

**Accuracy@1** is primary. **Pair accuracy** measures how often a same-class pair has higher class-profile similarity than a different-class pair. Direct pair ranking with Hyper-Sym's Siamese head is reported separately. Within each protocol, methods share the source checkpoint and evaluation episodes. Tables report percentages.

## LOOCV

The six folds are CUB, Cars, Dogs, Flowers, NABirds and Aircraft. Each fold uses an encoder trained on the other five domains. The final comparison uses 50 classes, K=10, ten queries per class and five split seeds. The main adapters come from E29, ten-epoch Hyper-Sym from E31, and VPG-L4 from E38. The three runs share splits and weights.

| Method | Accuracy@1 | Pair accuracy |
|---|---:|---:|
| TSA | **62.13** | **89.62** |
| Cosine classifier | 50.69 | 83.93 |
| VPG-L4 | 50.00 | 80.58 |
| Linear classifier | 47.59 | 82.30 |
| ProtoNet | 47.25 | 79.66 |
| Hyper-Sym | 45.96 | 84.50 |
| RelationNet | 45.57 | 76.97 |
| RelationGCN dense | 43.49 | 85.30 |
| RelationGCN depthwise | 39.00 | 81.19 |
| VPG-L3 | 32.23 | 64.50 |
| Siamese baseline | 31.02 | 70.70 |
| Prototype router¹ | 40.49 | — |
| Proto-Routed Hyper-Sym¹ | 36.81 | — |
| Class-kernel Hyper-Sym¹ | 28.03 | — |

¹ Completed E18–E19 checks use a separate K=10 split with at least 30 images per class. Hyper-Sym scored 46.15% accuracy@1 in their control run. A dash indicates that the common pair metric is unavailable for that protocol.

Hyper-Sym ranks sixth on accuracy@1 and third on class-profile pair accuracy among the matched runs. Its direct pair accuracy is 86.98% (95% CI 86.55–87.40). [Fold summary with CIs](results/preliminary_loocv_summary.md) · [E29 results with VPG-L4](results/loocv_resnet18_k10_classification_25plus_with_vpg_layers.csv) · [Separate checks E18–E19](experiments.md#e18-proto-routed-hyper-sym)

**What RelationGCN refers to.** The project has two adapters inspired by support-guided feature enhancement in the SAR detector of Chen et al. (2022). Both use `layer3` maps. The depthwise variant processes channels separately, while the dense variant mixes them with full kernels. The historical variant refers to the first pair-only LOOCV runs preceding the corrected E1–E2 runs. The exact source file for those early runs has not been established. E6 introduced the dense adapter as a reconstruction of the earlier channel-mixing design. The table reports both implementations from the shared E29 classification evaluation. [Run history](experiments.md#e6-dense-versus-depthwise-relationgcn-style-adapter-k10)

## Meta Omnium

Four OOD domains, five source seeds, 600 episodes per domain and setting, five classes and five queries per class. Each cell shows **accuracy@1 / pair accuracy**.

| Method | Variable K=1–5 | K=5 |
|---|---:|---:|
| TSA | **82.36 / 90.53** | **88.88 / 93.99** |
| VPG-L3 | 82.00 / 88.17 | 87.38 / 90.24 |
| VPG-L4 | 81.39 / 87.84 | 86.85 / 89.67 |
| ProtoNet | 80.18 / 86.87 | 85.51 / 88.55 |
| Linear classifier | 80.20 / 88.92 | 85.21 / 90.90 |
| Cosine classifier | 78.31 / 89.02 | 83.55 / 91.22 |
| Hyper-Sym | 73.52 / 81.69 | 81.82 / 85.35 |
| Siamese baseline | 71.33 / 80.53 | 75.20 / 81.93 |

Hyper-Sym trails TSA by 8.84 points [7.73, 9.95] in variable-shot and 7.06 points [6.36, 7.76] at K=5. Small support sets can limit pair adaptation: K=1 provides no positive support pairs. The comparison with LOOCV also changes domains, source training and task size. [Combined results and CIs](results/meta_omnium_final_with_vpg_layers_summary.csv)

## Meta-Album Micro

At K=10/20/30, the table uses the latest completed six-domain run with VPG from E38. K=5 is available on the two E36 domains. Both use five classes, five queries per class and three source seeds. Each run uses identical classes and queries across K, with nested support sets. Each cell shows **accuracy@1 / pair accuracy**.

| Method | K=5, 2 domains | K=10, 6 domains | K=20, 6 domains | K=30, 6 domains |
|---|---:|---:|---:|---:|
| TSA | **76.20 / 84.37** | **85.56 / 91.11** | **89.28 / 93.55** | **90.88 / 94.56** |
| Hyper-Sym | 73.59 / 80.32 | 82.96 / 88.83 | 87.45 / 92.31 | 88.90 / 92.90 |
| VPG-L4 | 75.61 / 82.71 | 83.32 / 87.18 | 85.98 / 88.17 | 86.82 / 88.51 |
| ProtoNet | 74.78 / 82.11 | 81.99 / 86.46 | 84.48 / 87.11 | 84.98 / 87.38 |
| VPG-L3 | 71.32 / 79.30 | 75.97 / 80.29 | 79.41 / 81.68 | 80.67 / 82.13 |
| Siamese baseline | 70.59 / 78.10 | — | — | — |

On six domains Hyper-Sym ranks second on accuracy@1 at K=20 and K=30, and second on pair accuracy at all three K values. The accuracy@1 gaps to TSA are 2.60 / 1.83 / 1.98 points. From K=10 to K=20 the gap narrows by an estimated 0.77 points (paired 95% CI [−1.26, 2.81]). On pair accuracy the same transition narrows the gap by 1.03 points [0.23, 1.83]. E39 is evaluating ten queries and five source seeds. [Six-domain results with CIs](results/meta_album_micro_six_domains_with_vpg_layers_summary.csv) · [Two-domain results with CIs](results/meta_album_micro_support_with_vpg_layers_summary.csv)

## Hyper-Sym checks and limitations

Experiments covered alpha initialization, pooling, learning-rate schedules, epoch count, layer choices, added convolutions, prototype routing, auxiliary classification loss and score aggregation. A scale of 0.75 gained 0.21 accuracy points on new seeds. Stride 2 accelerated the layer3 variant. Extending layer4 to 25 epochs gained 0.09 points [−1.26, 1.45] and lowered direct pair accuracy. The main configuration retains layer4 for generation and application, ten epochs and scale 1. [Experiment log](experiments.md)

Paired intervals reflect variation across seeds on fixed domains. External runs use locally sampled episodes. VPG-L3 and VPG-L4 port VPG to ResNet-18 feature maps and their global averages. [Protocols and reproduction](benchmark_protocols.md)

## Related work

- Parameter and filter generation: [Dynamic Filter Networks](https://papers.neurips.cc/paper_files/paper/2016/file/8bf1211fd4b7b94528899de0a43b9fb3-Paper.pdf), [HyperNetworks](https://openreview.net/pdf?id=rkpACe1lx), [dynamic kernels for few-shot learning](https://arxiv.org/abs/2112.03494).
- Adapters and comparison: [ProtoNet](https://arxiv.org/abs/1703.05175), [RelationNet](https://openaccess.thecvf.com/content_cvpr_2018/html/Sung_Learning_to_Compare_CVPR_2018_paper.html), [RelationGCN for SAR](https://doi.org/10.3390/rs14153669), [TSA](https://openaccess.thecvf.com/content/CVPR2022/papers/Li_Cross-Domain_Few-Shot_Learning_With_Task-Specific_Adapters_CVPR_2022_paper.pdf), [VPG](https://link.springer.com/chapter/10.1007/978-3-032-37035-8_12).
- Encoder and external datasets: [ResNet](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html), [Meta Omnium](https://openaccess.thecvf.com/content/CVPR2023/papers/Bohdal_Meta_Omnium_A_Benchmark_for_General-Purpose_Learning-to-Learn_CVPR_2023_paper.pdf), [Meta-Album](https://meta-album.github.io/paper/Meta-Album.pdf).
