# Benchmark evaluation protocols

This document defines the evaluation contract for the benchmark runners. It is
separate from `description.md` (which explains the research) and
`experiments.md` (which records completed experiments). The protocol is based
on the benchmarks' papers and official evaluation instructions.

## Shared classification protocol

- **Primary metric:** mean query-image top-1 classification accuracy per
  episode. The query labels are withheld from every method until prediction is
  complete.
- **Secondary metric:** pairwise ranking accuracy computed from the query
  class-score vectors, retained as a diagnostic related to the project's
  original objective. It is not the official benchmark metric and is not
  identical to every legacy pair evaluator. Never compare it numerically with
  published classification accuracy.
- Sample one fixed episode manifest per target/shot setting and use it for all
  methods and source-training seeds. Persist the manifest and its seed alongside
  the result CSV so reruns can use identical tasks.
- Report each dataset separately and the macro-average across datasets. Report
  the episode mean and 95% confidence interval. When source training uses five
  seeds, additionally report the mean and interval across the five seed-level
  means; do not conflate the seed interval with the episode interval.
- Freeze the benchmark test split. Use validation splits for model selection.
  Record the backbone, pretraining data, source-data use, target-support
  adaptation, transductive use of unlabeled query images, and per-episode
  training steps for every method.

## BSCD-FSL

The official challenge evaluates 5-way 5-shot, 5-way 20-shot, and 5-way
50-shot classification, with 15 query images per class. It requires the same
600 randomly sampled episodes for all submissions, reports mean accuracy and a
95% confidence interval, and directs participants to use the supplied evaluator
and episode files. The benchmark is MiniImageNet source training to four
held-out target domains: CropDiseases, EuroSAT, ISIC2018, and ChestX.

The runner's class-folder episode sampler reproduces these episode dimensions,
but it is **not** the official episode manifest/evaluator. Results from it must
be labelled as an independent re-evaluation, not official challenge scores.
For leaderboard-comparable results, use the official BSCD-FSL data split,
episode files, and evaluator. Existing source-trained project models are
evaluated in the source-trained track. Source-free CLIP methods are a distinct
track and must be reported separately because they do not train on MiniImageNet.

The [support-size launcher](scripts/run_bscd_fsl_support.ps1) runs Hyper-Sym,
TSA, VPG-L4, ProtoNet and the Siamese baseline on the same frozen MiniImageNet
ResNet-18 per seed. The local protocol uses nested supports at K=5/20/50 and
holds the 15 query images per class fixed, with 600 episodes per domain and
K across five source seeds. The default positive-pair cap for Hyper-Sym is
250 per class. Report accuracy@1, the common pair metric, and paired seed
intervals for the change in the TSA gap. CropDiseases uses the locally
prepared stratified sample. This setup is an independent evaluation.

```powershell
& .\scripts\run_bscd_fsl_support.ps1 -Pilot
& .\scripts\run_bscd_fsl_support.ps1
```

The pilot profiles one episode per domain and K using the existing source
seed 1 checkpoint. The full launcher reuses or trains source checkpoints
and resumes the matching output automatically. Use `-EpisodesPerSeed 50`
for a shorter comparison, with a separate output. `-EpisodeManifest` accepts
episodes in the runner's JSON format and disables local nested sampling.
Exact published comparisons still require the [original evaluator and dataset preparation](https://github.com/IBM/cdfsl-benchmark).

## Meta Omnium (classification only)

This project evaluates the classification task family only. Use the official
classification meta-train splits BCT_Mini_Trn, BRD_Mini_Trn, and CRS_Mini_Trn;
select models on the official ID and OOD validation splits; then evaluate on the
official OOD test datasets PLT_VIL_Mini, RESISC_Mini, SPT_Mini, and TEX_Mini.
Do not use those test datasets for model selection. Segmentation, keypoint, and
regression task families are outside this image-classification runner.

The benchmark paper reports a variable-shot setting (1 to 5 shots) and a
separate 5-way 5-shot setting, with five query images per class. It reports
classification accuracy and separates ID from OOD evaluation. The official
benchmark uses shared evaluation tasks; follow its task files and evaluator
for exact reproduction. The project runner's independent sampling must be
identified as such. Use 600 tasks per test dataset and setting where the
official task files are unavailable, with a fixed manifest shared across
methods. Report each OOD dataset and the OOD macro-average.

### Prepared run with the selected Hyper-Sym

```powershell
& .\scripts\run_meta_omnium_final.ps1
```

The prepared run uses layer4 GAP to generate the kernels, applies them to
layer4 and keeps the 10-epoch support budget. Episodes with one example in
each support class have no positive support pairs, so the pair adaptation
step is skipped on those episodes. Accuracy@1 is primary. Class-profile
pair ranking is a secondary common metric and direct pair ranking is
reported separately for Hyper-Sym.

The main set uses TSA, VPG-ResNet-L3, linear and cosine classification,
ProtoNet, the Siamese baseline and Hyper-Sym. A `-Dense` run adds dense
RelationGCN as a separate comparison. Pass the main run's `.episodes.json`
via `-EpisodeManifest` for exactly matched episodes. `-Pilot` runs only
40 episodes per setting with one source seed to measure runtime. Full runs
use 600 episodes for each of four targets and both shot settings, shared
across five source seeds. The runner resumes under the same options.
It reuses the source checkpoints available locally and trains missing seeds.
Include a compatible task manifest via `-EpisodeManifest` for externally
specified episodes. With the default local sampling, this is a project
evaluation on the Meta Omnium splits.

Two speed changes preserve the set of evaluated pairs. Target images are
decoded once while resident in a bounded CPU cache of 1,024 tensors per
active domain (about 588 MiB at 224×224 RGB float32). Hyper-Sym evaluates
the same query/support grid in batches of 64 across classes, sharing cached
frozen feature maps and reference kernels. In a synthetic 5-way 5-shot GPU
check the scores agreed within numerical tolerance, predictions matched, and
mean time of the classification scoring stage fell from about 101 to 75 ms.
This measures the head with precomputed features. Total runtime also includes
adaptation, I/O and other methods, especially TSA and dense RelationGCN.

## Meta-Album Micro support-size study

This study uses two official Micro datasets: [Danish Fungi](https://meta-album.github.io/datasets/FNG.html)
(OpenML 44272) and [Textures-ALOT](https://meta-album.github.io/datasets/TEX_ALOT.html)
(OpenML 44274). Both have 20 classes with 40 images per class. These targets
are separate from the Meta Omnium source datasets used for the shared
ResNet-18. This is a fixed-shot study on Meta-Album Micro subsets. The
[Cross-Domain MetaDL challenge](https://proceedings.mlr.press/v191/carrion-ojeda22a.html)
uses its own data splits and task protocol.

- Use the already trained Meta Omnium source checkpoints for seeds 1–3.
- Per target, use 150 episodes for each of K=5, 10 and 20, with 5 classes and
  5 query images per class. Each episode ID fixes the classes and queries.
  The support sets at K=5 and K=10 are prefixes of the K=20 support.
- Compare Hyper-Sym, the Siamese baseline, ProtoNet, TSA and VPG-ResNet-L3.
  Hyper-Sym uses layer4, 10 support epochs, and the same two-kernel head as
  the Meta Omnium run. Its number of support pairs and optimization steps
  can increase with K. The experiment measures that full adaptation recipe.
- Accuracy@1 is primary. Save pair ranking via class profiles for all
  methods and direct pair ranking for Hyper-Sym. Report separately by
  target and K, with source-seed intervals. To test whether the gap to TSA
  shrinks, compute paired seed differences at matched K on fixed episodes.

```powershell
& .\scripts\run_meta_album_micro.ps1 -Pilot
& .\scripts\run_meta_album_micro.ps1
```

The pilot runs 24 episodes (four per target and K, one seed). The full
configuration uses 2,700 episodes across the three seeds. The script prepares
the archives if needed and resumes repeated invocations from the matching CSV.
Results and the episode manifest use the `results/meta_album_micro_support`
prefix. Use the same `-Pilot` option when resuming the pilot.

The timing pilot on an RTX 4070 SUPER took 142.6 s end to end and
130.4 s inside the measured method calls. With the existing source
checkpoints and 900 episodes per K, the measured method times extrapolate
to 33 min for K=5, 51 min for K=10 and 161 min for K=20. Allow roughly
4–5 hours overall on the same GPU. The pilot measures four episodes per
target and K, so the estimate can shift with episode composition and
runtime overhead. See [pilot timings](results/meta_album_micro_support_pilot.csv).

### Six-domain extension

The extension keeps Danish Fungi and Textures-ALOT and adds [WHOI Plankton](https://meta-album.github.io/datasets/PLK.html),
[Stanford Dogs](https://meta-album.github.io/datasets/DOG.html), [RSI-CB](https://meta-album.github.io/datasets/RSICB.html),
and [Stanford 40 Actions](https://meta-album.github.io/datasets/ACT_40.html).
The downloaded Stanford Dogs Micro archive has 19 classes. All six archives
provide 40 images per class.
Use 50 matched episodes per domain and K, three existing source seeds,
5-way and five query images per class, with nested supports at K=10, 20 and
30. Compare Hyper-Sym, TSA and ProtoNet. Preserve the Hyper-Sym support
training recipe and record both the common pair score and its direct score.
The query classifier batches the same directed convolutions with shared
reference kernels. Keep the episode manifest with the run.
Report the paired change in Hyper-Sym minus TSA accuracy@1 by domain,
including the four new domains as a distinct replication set.

```powershell
& .\scripts\run_meta_album_micro.ps1 -SixDomains -Pilot
& .\scripts\run_meta_album_micro.ps1 -SixDomains
```

The pilot uses one episode per domain and K and one source seed. The full
run uses 2,700 episodes and resumes with the same options. The output prefix
is `results/meta_album_micro_six_domains`.

### Dedicated runtime and memory measurement

Run [the profiling launcher](scripts/run_meta_album_runtime.ps1) after E39
with exclusive use of the GPU. It profiles the eleven main methods on
Danish Fungi and Textures-ALOT with K=10/20/30, ten queries per class,
four matched episodes per domain and K, and source seed 1. Hyper-Sym
uses the optimized kernel bank. Each method starts with its own empty
feature cache and a cleared CUDA allocator cache. Phase times follow
method boundaries: TSA evaluation includes its adapted encoder pass,
while a frozen method can reuse features already extracted during its
support setup. Report full method time alongside both phases.

The CSV `results/meta_album_micro_runtime.csv` includes the maximum
PyTorch CUDA allocated and reserved memory over the sampled episodes
in MiB. These process-level counters include resident model weights
and cached tensors. Windows shared GPU memory has a separate counter.
The benchmark runs the same classification and common pair metric for
all methods. The sample describes runtime on this hardware and these
episodes. It uses one source seed.

## Methods and published comparison points

### BSCD-FSL: source-trained track

Use recent source-trained CDFSL methods with the same MiniImageNet source data
and the official 5/20/50-shot protocol. The 2026 CVPR TIR paper reports
5-way 1-shot and 5-way 5-shot results on the four BSCD-FSL target domains; it
uses CLIP ViT-B/16, target-support adaptation, and no source data. The paper's
published average is 58.20% (1-shot) and 68.44% (5-shot). It is a strong
**source-free reference**, not a directly comparable source-trained result, and
does not cover the official 20/50-shot settings.

As of 2026-11-25, a newer CoGA preprint (arXiv, 2026-11-17) reports 59.56%
(1-shot) and 68.96% (5-shot) on the same four domains, with CLIP and
source-free support adaptation. It is newer than TIR and claims the best
average in those two settings. Treat it as a preprint reference until peer
review/code/evaluation episode provenance are independently verified. Neither
source-free paper's headline score replaces the official 5/20/50 source-trained
benchmark comparison.

For an exact source-trained comparison in the 5/20-shot settings, the 2022
C³LR paper reports a ResNet-10 trained on MiniImageNet for 400 epochs and 600
test episodes. It improves over earlier unsupervised ProtoTransfer on most
domains, but it is a self-supervised method and its paper explicitly notes that
supervised baselines can be stronger. The project runner does not implement
C³LR's source pretraining objective.

### Recent training-free comparison

VPG (ECCV 2026) is a recent training-free CD-FSL method using frozen DINO
ViT-S/16 patch and CLS features. It reports 67.55% average on BSCD-FSL 5-way
5-shot over four target domains; its lightweight five-step episodic fine-tuning
variant reports 71.06%. The runner implements the training-free patch-gating
classifier as `vpg-dinov2`, but uses DINOv2-S/14 and this project's episode
sampler, so it is a faithful method-level port rather than an exact numerical
reproduction. These figures are not directly comparable with CoGA/TIR without
matching backbone, episode IDs, and adaptation settings.

### Meta Omnium

The 2023 benchmark paper compares meta-learners and transfer baselines across
ID/OOD datasets and task families. For single-task meta-training, ProtoNet had
the best average rank and reached 70.4% ID / 59.4% OOD classification accuracy
in the paper's variable-shot table. In its separate 5-shot table, ProtoNet
reached 74.3% ID / 64.0% OOD. These are aggregates across the paper's dataset
sets, not scores for only the four OOD image-classification targets used here.
ProtoNet itself dates to 2017; its Meta Omnium comparison was published in
2023. A frozen modern foundation encoder plus a prototype classifier is an
additional transfer baseline and must be labelled with its pretraining
provenance.

## Shared ResNet-18 comparison implementation

The controlled comparison runner now uses one source-trained ResNet-18
checkpoint per source seed for all included methods. ProtoNet, linear and
cosine heads, and RelationNet use the final pooled 512-D ResNet representation.
TSA uses residual matrix adapters throughout residual stages 1–4, a trainable
pre-classifier alignment, and nearest-centroid classification. Hyper-Sym and
both project RelationGCN adaptations consume layer3 maps. The dense-channel
RelationGCN is a separate, compute-heavy variant. The VPG-ResNet method is
explicitly an exploratory port using layer3 spatial cells in place of the
paper's ViT patch/CLS tokens; it is not presented as a faithful VPG reproduction.

`protonet-rn18` is a standard episodic prototype classifier over the common
ResNet-18 representation; it is not the Meta Omnium paper's meta-trained
ProtoNet. The existing DINOv2 ProtoNet/VPG results remain a separate
foundation-backbone comparison and are not mixed into this shared-encoder table.
The RelationGCN adaptation uses support-pair training, with a benchmark cap on
positive support pairs; 1-shot tasks have no positive pair and therefore skip
adapter training. Hyper-Sym also skips support adaptation when no positive
support pair exists. These are disclosed implementation choices for the
variable-shot protocol.

The folder-based sampler uses the official task dimensions and fixed shared
episode manifests, but not the official task IDs/evaluator. Results are an
independent re-evaluation, not leaderboard submissions. TSA's architecture is
based on the [CVPR 2022 paper and ablations](https://openaccess.thecvf.com/content/CVPR2022/papers/Li_Cross-Domain_Few-Shot_Learning_With_Task-Specific_Adapters_CVPR_2022_paper.pdf);
its inference recipe is a benchmark adaptation using support-label nearest
centroid optimization. Full exact reproduction still requires each method's
official source-training and task-evaluation recipe.

For compute efficiency, the benchmark runner caches frozen support feature maps
during Hyper-Sym adaptation. At large shot counts,
`--max-adapt-pos-pairs-per-class` caps sampled positive pairs per class, with a
balanced number of negative pairs (minimum 200). RelationGCN similarly caps
positive pairs per class (default 25) and uses five adaptation epochs in this
benchmark runner. The RelationNet head also caps sampled same-class pairs per
class at 25 by default. All support images remain available when scoring
queries.
These compute-bounded settings must be disclosed; they are not the official
benchmark evaluator or necessarily the original method's tuning recipe.

CoGA/TIR results above are published references, and their source-free CLIP
protocol must not be presented as if reproduced by this runner. The current
runner does not implement CoGA or TIR. CoGA is a recent preprint whose method
combines a support-competence gate, visual-token adaptation, class descriptions,
online crops, and snapshot ensembling; a plain CLIP classifier would not be a
valid CoGA baseline. Reproducing either method requires exact CLIP adaptation
code, prompts/token intervention, episode generation, and evaluation settings.

## Sources

- [BSCD-FSL official challenge protocol and data/evaluator links](https://www.learning-with-limited-labels.com/challenge)
- [Cross-Domain Few-Shot Learning benchmark paper (2020)](https://arxiv.org/abs/1912.07200)
- [Meta Omnium paper (CVPR 2023)](https://openaccess.thecvf.com/content/CVPR2023/papers/Bohdal_Meta_Omnium_A_Benchmark_for_General-Purpose_Learning-to-Learn_CVPR_2023_paper.pdf)
- [Meta Omnium official code and split configuration](https://github.com/edi-meta-learning/meta-omnium)
- [ProtoNet paper (NeurIPS 2017)](https://arxiv.org/abs/1703.05175)
- [TIR paper (CVPR 2026)](https://openaccess.thecvf.com/content/CVPR2026/papers/Yi_Addressing_Exacerbated_Attention_Sink_for_Source-Free_Cross-Domain_Few-Shot_Learning_CVPR_2026_paper.pdf)
- [CoGA preprint (arXiv, 2026)](https://arxiv.org/abs/2611.28104)
- [C³LR paper (ICIP 2022)](https://pure.tudelft.nl/ws/portalfiles/portal/167442594/Self_Supervised_Class_Cognizant_Few_Shot_Classification.pdf)
- [VPG paper (ECCV 2026)](https://link.springer.com/chapter/10.1007/978-3-032-37035-8_12)
- [DINOv2 paper (2023)](https://arxiv.org/abs/2304.07193)
- [DINOv3 official release (2025)](https://github.com/facebookresearch/dinov3)

---

# Протоколы оценки бенчмарков

Этот файл фиксирует протоколы воспроизводимой оценки отдельно от
`description.md` (описание исследования) и `experiments.md` (журнал завершённых
экспериментов). Основа — статьи и официальные инструкции бенчмарков.

## Общий протокол классификации

- **Основная метрика:** средняя top-1 точность классификации query-изображений
  в эпизоде. Метки query недоступны методу до получения предсказаний.
- **Дополнительная метрика:** попарная точность ранжирования по векторам
  классификационных score, как диагностическая метрика, связанная с исходной
  задачей проекта. Это не официальная метрика benchmark-а и не точное
  воспроизведение каждого старого pair-evaluator-а. Её нельзя напрямую
  сравнивать с опубликованной точностью классификации.
- Для каждого target/shot фиксируется один список эпизодов, общий для всех
  методов и seed обучения source-модели. Список эпизодов и seed сохраняются,
  чтобы повторные запуски использовали те же задачи.
- Отчитывать каждый датасет отдельно и макро-среднее по датасетам. Приводить
  среднее по эпизодам и 95% доверительный интервал. При пяти seed обучения
  source-модели отдельно приводить среднее и интервал по пяти средним каждого
  seed; это не тот же интервал, что доверительный интервал по эпизодам.
- Test-раздел не используется для выбора модели. Фиксировать backbone,
  предобучающие данные, использование source-данных, адаптацию на target
  support, трансдуктивное использование неразмеченных query и число шагов
  обучения на эпизод.

## BSCD-FSL

Официальный challenge использует 5-way 5-shot, 5-way 20-shot и 5-way 50-shot;
в каждом классе 15 query-изображений. Для согласованности требуется общий для
всех участников набор из 600 случайных эпизодов, средняя точность и 95%
доверительный интервал; участникам предписано использовать выданный evaluator
и файлы эпизодов. Source — MiniImageNet, целевые домены — CropDiseases,
EuroSAT, ISIC2018 и ChestX.

Сэмплер runner-а по папкам классов воспроизводит геометрию эпизода, но **не**
официальные episode ID и evaluator. Такие числа нужно обозначать как отдельную
переоценку, а не официальные результаты challenge. Для точного сравнения с
leaderboard следует использовать официальные разделения, эпизоды и evaluator.
Модели проекта, обученные на source, относятся к source-trained треку.
Source-free CLIP-методы относятся к отдельному треку: они не обучаются на
MiniImageNet.

## Meta Omnium (только классификация)

Для выбранной конфигурации Hyper-Sym подготовлен
[`run_meta_omnium_final.ps1`](scripts/run_meta_omnium_final.ps1).
Он использует layer4 для генерации и свёртки и 10 эпох адаптации.
Основная метрика accuracy@1. Прямая парная оценка Hyper-Sym и общая
оценка по профилям классов пишутся отдельно. По умолчанию используются
четыре OOD домена, 600 эпизодов на режим, пять seed и режимы variable
1–5 shot и 5 shot. `-Pilot` даёт короткий замер времени, `-Dense`
запускает dense RelationGCN отдельно. Подробности и замер ускорения
приведены в английской части протокола выше.

Проект оценивает только семейство задач классификации. Для обучения используются
официальные classification meta-train split-ы BCT_Mini_Trn, BRD_Mini_Trn и
CRS_Mini_Trn; выбор модели проводится по официальным ID и OOD validation split-ам;
затем оценка выполняется на официальных OOD test-наборах PLT_VIL_Mini,
RESISC_Mini, SPT_Mini и TEX_Mini. Test-наборы не используются для подбора
модели. Сегментация, keypoints и регрессия не входят в этот runner.

В статье benchmark рассматриваются variable-shot режим от 1 до 5 примеров и
отдельный режим 5-way 5-shot, по пять query на класс. Метрика — accuracy,
результаты делятся на ID и OOD. Для точного воспроизведения нужны общие
официальные evaluation tasks и evaluator. При их отсутствии независимый runner
должен явно маркировать собственный sampling. Использовать 600 задач на каждый
OOD test-датасет и режим с фиксированным manifest, общим для всех методов.
Отчитывать каждый OOD-датасет и макро-среднее OOD.

## Методы и опубликованные точки сравнения

### BSCD-FSL: source-trained трек

Сравнивать современные source-trained CDFSL методы с одинаковыми source-данными
MiniImageNet и официальными режимами 5/20/50-shot. Статья TIR (CVPR 2026)
публикует 5-way 1-shot и 5-way 5-shot на четырёх целевых доменах BSCD-FSL;
используются CLIP ViT-B/16, адаптация на target support и отсутствие source
данных. Средние опубликованные результаты — 58.20% (1-shot) и 68.44% (5-shot).
Это сильная **source-free справочная точка**, но она напрямую несопоставима с
source-trained треком и не охватывает официальные 20/50-shot.

По состоянию на 25.11.2026 более новая preprint-статья CoGA (arXiv, 17.11.2026)
заявляет 59.56% (1-shot) и 68.96% (5-shot) на тех же четырёх доменах с CLIP и
source-free адаптацией по support. Она новее TIR и заявляет лучшие средние в
этих режимах. Пока это preprint: до независимой проверки рецензирования,
доступности кода и происхождения episode manifest результат следует считать
опубликованной справочной цифрой. Ни один из source-free результатов не заменяет
официальное сравнение source-trained методов на 5/20/50-shot.

Для source-trained сравнения в режимах 5/20-shot статья C³LR 2022 года
использует ResNet-10, обученный на MiniImageNet 400 эпох, и 600 test-эпизодов.
По сравнению с более ранним unsupervised ProtoTransfer C³LR улучшает результаты
на большинстве доменов; сама статья отмечает, что supervised методы могут быть
сильнее. Source pretraining objective C³LR runner проекта не реализует.

### Современный training-free метод

VPG (ECCV 2026) — современный training-free CD-FSL метод на замороженных patch
и CLS представлениях DINO ViT-S/16. В статье указано среднее 67.55% на BSCD-FSL
5-way 5-shot по четырём target-доменам; вариант с пятью шагами episodic
fine-tuning сообщает 71.06%. В runner добавлена training-free patch-gating
реализация `vpg-dinov2`, но используется DINOv2-S/14 и sampler проекта, поэтому
это перенос алгоритма, а не точное числовое воспроизведение. Эти результаты не
сравнивать напрямую с CoGA/TIR без совпадения backbone, episode ID и адаптации.

### Meta Omnium

В статье benchmark 2023 года сравниваются meta-learners и transfer-baselines на
ID/OOD датасетах и разных семействах задач. Среди single-task meta-training
методов ProtoNet получил лучший средний ранг и 70.4% ID / 59.4% OOD accuracy
классификации в variable-shot таблице. В отдельной таблице 5-shot ProtoNet
получил 74.3% ID / 64.0% OOD. Это агрегаты по наборам датасетов статьи, а не
результаты только на четырёх используемых здесь OOD classification target.
Алгоритм ProtoNet опубликован в 2017 году; его сравнение в Meta Omnium — в
2023-м. Замороженный современный foundation encoder с классификатором-прототипом
— дополнительная transfer-точка с явным указанием предобучения.

## Реализация и ограничения

Runner реализует методы проекта, frozen DINOv2-S/14 ProtoNet и VPG, а также
опционально DINOv3-S/16 ProtoNet. DINOv2 опубликован в 2023 году, DINOv3 выпущен
в 2025 году, VPG опубликован на ECCV 2026. Для DINOv3 пользователь должен сам
получить локальный официальный репозиторий и checkpoint после принятия условий
лицензии. Это современные representation/training-free baselines, но не
source-trained CDFSL-методы. `protonet` здесь
— episodic prototype classifier на source-trained Siamese-представлении, а
**не** официальный meta-trained ProtoNet Meta Omnium. Локальные эпизоды из папок
классов и source-обучение проекта также не воспроизводят полностью training
pipeline benchmark-ов. Эти скрипты дают стандартные метрики классификации для
контролируемого сравнения методов проекта; точное воспроизведение требует
официальных task manifest-ов, evaluator-а и training recipe конкретного метода.

Для ускорения адаптации Hyper-Sym runner кэширует замороженные признаки
support. При 5- и 20-shot используются все положительные пары. При 50-shot
параметр `--max-adapt-pos-pairs-per-class 250` ограничивает число случайных
положительных пар на класс; отрицательных берётся сбалансированное число (не
менее 200). Пять эпох адаптации сохраняются, а при оценке query используются
все support-изображения. Это вычислительно ограниченный вариант адаптации,
который нужно явно указывать; он не является официальным методом или
evaluator-ом benchmark-а.

Результаты CoGA/TIR — опубликованные ориентиры, а не результат запуска этих
runner-ов. CoGA/TIR здесь пока не реализованы. CoGA — недавний preprint, метод
сочетает gate по компетентности support, изменение visual tokens, описания
классов, online crops и ансамбль снимков обучения; обычный CLIP classifier не
будет корректной реализацией CoGA. Для воспроизведения нужны точный CLIP
adaptation-код, prompts/token intervention, генерация эпизодов и протокол оценки.

## Источники

- [Официальный протокол и ссылки на данные/evaluator BSCD-FSL](https://www.learning-with-limited-labels.com/challenge)
- [Статья бенчмарка Cross-Domain Few-Shot Learning (2020)](https://arxiv.org/abs/1912.07200)
- [Статья Meta Omnium (CVPR 2023)](https://openaccess.thecvf.com/content/CVPR2023/papers/Bohdal_Meta_Omnium_A_Benchmark_for_General-Purpose_Learning-to-Learn_CVPR_2023_paper.pdf)
- [Официальный код и конфигурация split-ов Meta Omnium](https://github.com/edi-meta-learning/meta-omnium)
- [Статья ProtoNet (NeurIPS 2017)](https://arxiv.org/abs/1703.05175)
- [Статья TIR (CVPR 2026)](https://openaccess.thecvf.com/content/CVPR2026/papers/Yi_Addressing_Exacerbated_Attention_Sink_for_Source-Free_Cross-Domain_Few-Shot_Learning_CVPR_2026_paper.pdf)
- [Preprint CoGA (arXiv, 2026)](https://arxiv.org/abs/2611.28104)
- [Статья C³LR (ICIP 2022)](https://pure.tudelft.nl/ws/portalfiles/portal/167442594/Self_Supervised_Class_Cognizant_Few_Shot_Classification.pdf)
- [Статья VPG (ECCV 2026)](https://link.springer.com/chapter/10.1007/978-3-032-37035-8_12)
- [Статья DINOv2 (2023)](https://arxiv.org/abs/2304.07193)
- [Официальный релиз DINOv3 (2025)](https://github.com/facebookresearch/dinov3)
