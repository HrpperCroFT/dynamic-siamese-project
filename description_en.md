# Hyper-Sym: dynamic kernels for cross-domain few-shot comparison

[Русская версия](description.md)

## Architecture and adaptation

Hyper-Sym compares images from novel classes when transferring between domains. A frozen ResNet-18 computes maps for both images. The generator takes the global average of the reference image's `layer4` map and produces two banks of 3×3 kernels with 16 output channels each. The kernels operate on the second image's `layer4` map. After batch normalization, GELU and global average pooling, an MLP maps the concatenated responses to the directional score `h(a→b)`.

Hyper scores one direction. Hyper-Sym computes `cos(e(a), e(b)) + α · (h(a→b) + h(b→a)) / 2`, where `e` is the output of the shared encoder and its embedding head. The trainable coefficient `α` starts at 0.1. To classify a query, the model averages its similarity scores against all support examples of each class.

The generator, dynamic head and `α` adapt on labeled support pairs. Positive pairs contain images from the same class and negative pairs contain images from different classes. The main runs use ten epochs of AdamW at a constant learning rate of 0.0003. The number of updates per epoch grows with K. External runs cap positive pairs at 250 per class. Queries are evaluated after adaptation.

**Accuracy@1** is primary. **Pair accuracy** measures how often a same-class pair has higher class-profile similarity than a different-class pair. Direct pair ranking with Hyper-Sym's Siamese head is reported separately. Within each protocol, methods share the source checkpoint and evaluation episodes. Tables report percentages.

## LOOCV

The six folds are CUB, Cars, Dogs, Flowers, NABirds and Aircraft. Each fold uses an encoder trained on the other five domains, with a common budget of 50 classes and 27 images per class per source domain. The final comparison uses 50 target classes with at least 25 images each, K=10 and ten queries per class. Five seeds vary support/query sampling and adaptation with the source weights fixed. The main adapters come from E29, ten-epoch Hyper-Sym from E31, and VPG-L4 from E38. The three runs share splits and weights.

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

¹ Completed E18–E19 checks use a separate K=10 split with at least 30 images per class. PR-Hyper selects the nearest class prototype from the image features and uses a precomputed kernel from that class's first support example. The class-kernel variant scores every class. Hyper-Sym scored 46.15% accuracy@1 in their control run. A dash indicates that the common pair metric is unavailable for that protocol.

Hyper-Sym ranks sixth on accuracy@1 and third on class-profile pair accuracy among the matched runs. Its direct pair accuracy is 86.98% (95% CI 86.55–87.40). [Fold summary with CIs](results/preliminary_loocv_summary.md) · [E29 results with VPG-L4](results/loocv_resnet18_k10_classification_25plus_with_vpg_layers.csv) · [Separate checks E18–E19](experiments.md#e18-proto-routed-hyper-sym)

**What RelationGCN refers to.** The project has two adapters inspired by support-guided feature enhancement in the SAR detector of Chen et al. (2022). Both enhance `layer3` maps with reference-conditioned kernels. The depthwise variant uses local, position-specific kernels that process channels separately. The dense variant uses four full channel-mixing kernels. The historical variant refers to the first pair-only LOOCV runs preceding the corrected E1–E2 runs. The exact source file for those early runs has not been established. E6 introduced the dense adapter as a reconstruction of the earlier channel-mixing design. The table reports both implementations from the shared E29 classification evaluation. [Run history](experiments.md#e6-dense-versus-depthwise-relationgcn-style-adapter-k10)

## Meta Omnium

The four OOD domains are PlantVillage, RESISC, 73 Sports and Textures. Five source seeds provide different source weights. Each domain and setting uses 600 episodes with five classes and five queries per class. Each cell shows **accuracy@1 / pair accuracy**.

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

The six domains are Danish Fungi, Textures-ALOT, WHOI Plankton, Stanford Dogs, RSI-CB and Stanford 40 Actions. At K=10/20/30, the table uses the latest completed six-domain run with VPG from E38. K=5 is available on Danish Fungi and Textures-ALOT from E36. Both use five classes, five queries per class and three source seeds. Each run uses identical classes and queries across K, with nested support sets. Each cell shows **accuracy@1 / pair accuracy**.

| Method | K=5, 2 domains | K=10, 6 domains | K=20, 6 domains | K=30, 6 domains |
|---|---:|---:|---:|---:|
| TSA | **76.20 / 84.37** | **85.56 / 91.11** | **89.28 / 93.55** | **90.88 / 94.56** |
| Hyper-Sym | 73.59 / 80.32 | 82.96 / 88.83 | 87.45 / 92.31 | 88.90 / 92.90 |
| VPG-L4 | 75.61 / 82.71 | 83.32 / 87.18 | 85.98 / 88.17 | 86.82 / 88.51 |
| ProtoNet | 74.78 / 82.11 | 81.99 / 86.46 | 84.48 / 87.11 | 84.98 / 87.38 |
| VPG-L3 | 71.32 / 79.30 | 75.97 / 80.29 | 79.41 / 81.68 | 80.67 / 82.13 |
| Siamese baseline¹ | 70.59 / 78.10 | — | — | — |

¹ The Siamese baseline was evaluated on both E36 domains at all three K values. It scored **73.19 / 78.91** at K=10 and **74.67 / 79.51** at K=20. The dashes mark the six-domain run, which did not include this method. [E36 summary](results/meta_album_micro_support_with_vpg_layers_summary.csv)

On six domains Hyper-Sym ranks second on accuracy@1 at K=20 and K=30, and second on pair accuracy at all three K values. The accuracy@1 gaps to TSA are 2.60 / 1.83 / 1.98 points. From K=10 to K=20 the gap narrows by an estimated 0.77 points (paired 95% CI [−1.26, 2.81]). On pair accuracy the same transition narrows the gap by 1.03 points [0.23, 1.83]. E39 is evaluating ten queries and five source seeds. [Six-domain results with CIs](results/meta_album_micro_six_domains_with_vpg_layers_summary.csv) · [Two-domain results with CIs](results/meta_album_micro_support_with_vpg_layers_summary.csv)

The change varies across domains. From K=10 to K=30 the mean accuracy@1 gap on Stanford Dogs shrank from 2.05 to 0.21 points, while on Danish Fungi it grew from 2.35 to 4.00 points. Both models approach 100% on Textures-ALOT. These six domains support an increase in Hyper-Sym accuracy@1 with K, while the change in its gap to TSA remains uncertain.

## Hyper-Sym checks and limitations

Experiments covered alpha initialization, pooling, learning-rate schedules, epoch count, layer choices, added convolutions, prototype routing, auxiliary classification loss and score aggregation. A scale of 0.75 gained 0.21 accuracy points on new seeds. Stride 2 accelerated the layer3 variant. Extending layer4 to 25 epochs gained 0.09 points [−1.26, 1.45] and lowered direct pair accuracy. The main configuration retains layer4 for generation and application, ten epochs and scale 1. [Experiment log](experiments.md)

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
