# Project scripts

Run commands from the repository root with `.venv\Scripts\python.exe`.

- `download_datasets.py`: fetches publicly reachable datasets and reports data
  that needs manual acquisition or label preparation.
- `cross_validate.py`, `few_shot_eval.py`: core evaluation entry points.
- `run_all_experiments.py`, `run_*_sweep.py`, `sweep_*.py`: project experiment
  orchestration and parameter sweeps.
- `run_bscd_fsl.py`, `run_meta_omnium.py`: episodic classification runners for
  the classification portions of external benchmarks.
- `analysis/`: CSV merging/comparison and diagnostic helpers.

Scripts resolve the project root from their own location. Relative CLI paths
are interpreted from the project root.

## Pairwise scoring on the project's six-domain LOOCV

The original LOOCV runner can now evaluate the external frozen DINOv2-S/14
ProtoNet and VPG classifiers alongside the project's pair-scoring models. For
example, to compare them under the existing K=10, five-seed protocol (this is
an invocation example; it has not been run):

```powershell
.venv\Scripts\python.exe scripts\cross_validate.py `
  --datasets cub,cars,dogs,flowers,nabirds,aircraft `
  --arches baseline,hyper-sym,relationgcn,dinov2-proto,vpg-dinov2 `
  --seeds 1,2,3,4,5 --K 10 --M-per-class 10 `
  --neg-same-domain-ratio 0.5 --lr-side 3e-4 --adapt-epochs 5 `
  --feature-level l4 --n-kernels 2 --out-ch 16 `
  --output results/loocv_k10_external_pair.csv
```

The pair-accuracy statistic is the same positive-vs-negative pair ranking
procedure across methods. Hyper-Sym and the Siamese methods provide a direct
query-pair score. DINOv2-ProtoNet and VPG produce per-query class-score vectors;
for them the runner uses cosine similarity between two query score vectors,
then applies the same pair-ranking statistic. Thus the metric is comparable as
a ranking statistic, but the score source differs and must be disclosed. This
does not turn their classification output into a native image-pair model.
These external methods use frozen DINOv2 pretraining and do not train on the
five source domains; report them as a separate transfer track from the
source-trained methods. DINOv2 weights must be available through the official
Torch Hub cache or fetched on first use. Their target-time adaptation is
closed-form (support prototypes for DINOv2-ProtoNet, support patch dictionaries
for VPG), with no optimizer steps, so their measured training time is expected
to be zero; the query feature extraction and scoring are recorded as inference
time.

## External benchmark runners

The runners report query top-1 classification accuracy as the primary metric
and pairwise ranking accuracy as a secondary metric. All methods and five
source-training seeds receive the same deterministic episodes. The default is
600 episodes per target and shot setting. BSCD-FSL uses 15 query images per
class; Meta Omnium uses five.

These scripts sample episodes from class folders. They do not load official
BSCD-FSL episode IDs or Meta Omnium task manifests, so their results are
independent re-evaluations, not official benchmark scores. Follow
[`benchmark_protocols.md`](../benchmark_protocols.md) for exact requirements,
published comparisons, and compatibility limits. Each completed run writes a
reusable episode manifest next to its CSV as `<output>.episodes.json`; pass it
with `--episode-manifest` to reuse those exact images.

## Controlled ResNet-18 LOOCV

`run_resnet18_comparison.py` can limit a run to selected methods with
`--methods hyper-sym`. Hyper-Sym defaults to `--hyper-alpha-init 0.1` and
`--hyper-head-pooling gap`; `gap_top5` tests a 50/50 blend of global average
and top-five spatial responses. Adaptation uses five epochs, AdamW at the
constant `--lr-side` learning rate, and no scheduler by default. An optional
per-epoch cosine schedule is available with `--adapt-scheduler cosine`, but it
was not beneficial at K=5 in the recorded check. See E9/E10 in
[`experiments.md`](../experiments.md). To extend a K=5/10 split manifest with a
single-K run, the runner reuses the same queries and takes a prefix of the
stored support indices. `--target-adapt-updates N` makes Hyper-Sym derive the
number of epochs from each support set's positive/negative pair count, which
can keep the optimizer-update budget similar across K values; the emitted CSV
records the effective epoch and optimizer-update counts.

Expected data layout:

```text
<dataset-split>/
  <class-name>/
    image-001.jpg
```

BSCD-FSL expects `data/bscd_fsl/miniImageNet/train/` as source and
`CropDiseases/`, `EuroSAT/`, `ISIC/`, `ChestX/` as target class folders. Public
sources can be prepared with the scripts below. CropDisease uses a deterministic
stratified 43,456-image sample from the public PlantVillage RGB archive because
the mirror does not publish the original benchmark image list; that result is
an independent re-evaluation. ChestX uses the released 25,848-image, seven-class
test manifest from the public DARA CDFSL repository and the public NIH S3 mirror.
The other three target folders are built from the official benchmark source
archives/splits. The standard task shape is 5-way 5/20/50-shot with 15 queries
per class:

```powershell
.venv\Scripts\python.exe scripts\prepare_bscd_minimagenet.py --data-root data\bscd_fsl
.venv\Scripts\python.exe scripts\prepare_bscd_cropdisease.py
.venv\Scripts\python.exe scripts\prepare_bscd_eurosat.py
.venv\Scripts\python.exe scripts\prepare_bscd_isic.py
.venv\Scripts\python.exe scripts\prepare_bscd_chestx.py
.venv\Scripts\python.exe scripts\run_bscd_fsl.py --shots 5,20,50
```

For a long run that was interrupted, repeat the original command with the same
options and add `--resume`. Complete target/shot/seed blocks are skipped; an
unfinished block is recomputed from episode 0. Keep the dataset paths and model
options unchanged so the saved configuration and source checkpoints match.

Meta Omnium uses classification meta-train splits `BCT_Mini_Trn`,
`BRD_Mini_Trn`, and `CRS_Mini_Trn`, and OOD test splits `PLT_VIL_Mini`,
`RESISC_Mini`, `SPT_Mini`, `TEX_Mini`. It runs variable 1–5-shot and fixed
5-shot, with five queries per class:

```powershell
.venv\Scripts\python.exe scripts\prepare_meta_omnium.py --data-root data\meta_omnium
.venv\Scripts\python.exe scripts\run_meta_omnium.py --shots variable,5
```

If interrupted, resume with the same options and add `--resume`. The runner
skips complete target/shot/seed blocks, validates the existing CSV/config, and
rebuilds a deterministic episode manifest if the run was stopped before it was
saved. An incomplete block is recomputed from its first episode.

`prepare_meta_omnium.py` downloads the seven needed public classification
archives from the official Meta Omnium Drive and maps the supplied `info.json`
labels into class folders. It requires `gdown` (included in `requirements.txt`).
The OOD test split archives are included; no Meta Omnium ID test or validation
split is used by this project run. This remains the project's independent
episode sampler, not the official task-manifest evaluator.

The default architecture set includes the project's Siamese baseline, a
support-set ProtoNet classifier, support-trained linear and cosine classifiers,
Hyper-Sym, frozen DINOv2-S/14 + ProtoNet, and the ECCV 2026 VPG patch-gating
classifier over the same frozen DINOv2 features. DINOv2 requires internet access
or an existing official torch.hub cache on first use. To add the newer DINOv3-S/16
frozen transfer baseline, accept Meta's model terms, clone the official
repository, download its checkpoint, then pass `--arches dinov3-proto` plus
`--dinov3-repo` and `--dinov3-weights`. The script does not fetch gated weights
automatically. Published source-free CLIP methods TIR and CoGA are documented
as references but are not implemented by these runners; they use a different
source-free protocol and are not interchangeable with source-trained
comparisons.

Set `--data-root` to change the data root. Repeat `--source NAME=PATH` or
`--target NAME=PATH` to override a split path. The runner never downloads data
implicitly; invoke preparation scripts explicitly. `requirements-data.txt`
lists the extra optional data packages. `--source-images-per-class 100` caps
source data per class; `0` uses all available data. `--force-training` ignores
cached source checkpoints; `--force-output` replaces an existing CSV. Outputs default to
`results/bscd_fsl_classification.csv` and
`results/meta_omnium_classification.csv`.

## Shared frozen ResNet-18 comparison on external benchmarks

The shared ResNet runners cache frozen features by stage for each episode and
checkpoint. LOOCV also reuses the features of the nested support and shared
query images across K values. Hyper-Sym accepts `--feature-level` and both
RelationGCN variants accept `--relationgcn-feature-level` in
`run_resnet18_comparison.py`, `run_bscd_fsl.py`, and `run_meta_omnium.py`.
Both options default to `l3`. Changing a stage starts a new experimental
configuration. Dense RelationGCN depends on the square of the channel count,
so using `l4` increases its kernel storage and compute substantially.

A method that first requests frozen features pays the shared extraction cost
in its recorded wall time. Compare full run or full episode times when
measuring the effect of caching. Use a fresh timing run to compare with a
run that started before these optimizations.


`run_bscd_fsl.py` and `run_meta_omnium.py` now support the same source-trained
ResNet-18 encoder for all comparison methods: pair baseline, ProtoNet, linear
and cosine heads, RelationNet, depthwise and dense RelationGCN, Hyper-Sym,
multi-stage TSA, and a clearly labelled VPG-ResNet layer3 port. Standard heads
use final GAP features; Hyper-Sym and RelationGCN use layer3. TSA follows the
paper's multi-stage residual matrix adapters, beta alignment, and nearest
centroid structure. The VPG port is exploratory because the paper uses ViT
patch/CLS tokens.

The full protocol uses 600 episodes per target/shot setting and five source
seeds. The CSV is paired with `.config.json` and `.episodes.json` files. Partial
episode scores are saved every 20 episodes; resume with the identical command
and `--resume`. Outputs for the current controlled comparison are
`results/meta_omnium_resnet18_shared.csv` and
`results/bscd_fsl_resnet18_shared.csv`. The earlier DINOv2-based benchmark run
is kept separately and is not a shared-backbone comparison.

Example launch commands from the worktree root:

```powershell
..\..\.venv\Scripts\python.exe scripts\run_meta_omnium.py `
  --data-root ..\..\data\meta_omnium --seeds 1,2,3,4,5 `
  --shots variable,5 --episodes-per-seed 600 --feature-level l3 `
  --arches baseline-rn18,protonet-rn18,linear-rn18,cosclf-rn18,relationnet-rn18,relationgcn,relationgcn-full,hyper-sym,tsa-resnet18,vpg-resnet-l3 `
  --output results\meta_omnium_resnet18_shared.csv

..\..\.venv\Scripts\python.exe scripts\run_bscd_fsl.py `
  --data-root ..\..\data\bscd_fsl --seeds 1,2,3,4,5 `
  --shots 5,20,50 --episodes-per-seed 600 --feature-level l3 `
  --arches baseline-rn18,protonet-rn18,linear-rn18,cosclf-rn18,relationnet-rn18,relationgcn,relationgcn-full,hyper-sym,tsa-resnet18,vpg-resnet-l3 `
  --output results\bscd_fsl_resnet18_shared.csv
```

Add `--resume` to continue from saved 20-episode partial blocks.

## Сравнение на внешних benchmark-ах с общим ResNet-18

`run_bscd_fsl.py` и `run_meta_omnium.py` теперь сравнивают методы на одном
source-trained ResNet-18 encoder: pair baseline, ProtoNet, linear/cosine
головы, RelationNet, depthwise и dense RelationGCN, Hyper-Sym, multi-stage TSA
и явно обозначенный VPG-ResNet порт на layer3. Стандартные головы используют
финальные GAP-фичи; Hyper-Sym и RelationGCN работают с layer3. TSA следует
многоуровневой архитектуре статьи с residual matrix adapters, beta alignment и
nearest-centroid классификацией. VPG-ResNet является исследовательским портом,
поскольку в статье используются patch/CLS токены ViT.

Полный протокол: 600 эпизодов на target/shot и пять source seed. CSV хранит
параметры в `.config.json` и общий episode manifest в `.episodes.json`;
промежуточные метрики сохраняются каждые 20 эпизодов. Для продолжения используйте
ту же команду с `--resume`. Результаты этого сравнения записываются в
`results/meta_omnium_resnet18_shared.csv` и
`results/bscd_fsl_resnet18_shared.csv`. Ранее полученные результаты с DINOv2
остаются отдельным сравнением моделей с разными backbone.

## Внешние benchmark-ы

Основная метрика runner-ов — query top-1 classification accuracy,
дополнительная — попарная точность ранжирования. Все методы и пять seed
source-обучения получают одинаковые детерминированные эпизоды. По умолчанию
используется 600 эпизодов на каждый target/shot. В BSCD-FSL — 15 query на класс,
в Meta Omnium — пять.

Скрипты сами формируют эпизоды из папок классов. Они не загружают официальные
episode ID BSCD-FSL или task manifest Meta Omnium; поэтому результаты являются
независимой переоценкой, а не официальными результатами benchmark-а. Полные
требования и ограничения приведены в
[`benchmark_protocols.md`](../benchmark_protocols.md).
После завершения рядом с CSV сохраняется повторно используемый manifest
`<output>.episodes.json`; передайте его через `--episode-manifest`, чтобы
использовать те же изображения в повторном запуске.

Ожидаемая структура:

```text
<dataset-split>/
  <class-name>/
    image-001.jpg
```

Для BSCD-FSL source — `data/bscd_fsl/miniImageNet/train/`, target-папки —
`CropDiseases/`, `EuroSAT/`, `ISIC/`, `ChestX/`. Публичные источники можно
подготовить командами ниже. Для CropDisease строится стратифицированная
выборка 43 456 изображений из RGB-части PlantVillage: зеркало не содержит
исходный image-list benchmark-а, поэтому это независимая переоценка. Для
ChestX используется опубликованный список 25 848 изображений и семи классов из
публичного репозитория DARA CDFSL, а сами снимки скачиваются с публичного NIH
S3 mirror. Остальные три домена подготовлены из официальных архивов/split-ов.
Задача — 5-way 5/20/50-shot, 15 query на класс:

```powershell
.venv\Scripts\python.exe scripts\prepare_bscd_minimagenet.py --data-root data\bscd_fsl
.venv\Scripts\python.exe scripts\prepare_bscd_cropdisease.py
.venv\Scripts\python.exe scripts\prepare_bscd_eurosat.py
.venv\Scripts\python.exe scripts\prepare_bscd_isic.py
.venv\Scripts\python.exe scripts\prepare_bscd_chestx.py
.venv\Scripts\python.exe scripts\run_bscd_fsl.py --shots 5,20,50
```

Если долгий запуск прервался, повторите исходную команду с теми же параметрами
и добавьте `--resume`. Завершённые блоки target/shot/seed будут пропущены,
незавершённый блок пересчитается с эпизода 0. Не меняйте пути к данным и
параметры моделей: они должны соответствовать сохранённой конфигурации и
source-checkpoint-ам.

Для Meta Omnium source — classification meta-train split-ы `BCT_Mini_Trn`,
`BRD_Mini_Trn`, `CRS_Mini_Trn`; OOD test — `PLT_VIL_Mini`, `RESISC_Mini`,
`SPT_Mini`, `TEX_Mini`. Запускаются variable 1–5-shot и фиксированный 5-shot,
по пять query на класс:

```powershell
.venv\Scripts\python.exe scripts\prepare_meta_omnium.py --data-root data\meta_omnium
.venv\Scripts\python.exe scripts\run_meta_omnium.py --shots variable,5
```

Если запуск прервался, повторите ту же команду с теми же параметрами и добавьте
`--resume`. Runner пропустит полностью сохранённые блоки target/shot/seed,
проверит CSV и конфигурацию и восстановит детерминированный episode manifest,
если запуск остановился до его сохранения. Незавершённый блок будет пересчитан
с первого эпизода.

`prepare_meta_omnium.py` скачивает семь публичных classification-архивов из
официального Google Drive Meta Omnium и по меткам в `info.json` раскладывает
изображения в папки классов. Нужен `gdown` (добавлен в `requirements.txt`).
Архивы OOD test включены; ID test и validation здесь не используются. Оценка
по-прежнему формирует независимые эпизоды проекта, а не использует официальный
task-manifest evaluator.

Набор методов по умолчанию: Siamese baseline проекта, ProtoNet-классификатор,
обучаемый по support линейный и cosine классификаторы, Hyper-Sym, frozen
DINOv2-S/14 + ProtoNet и VPG patch-gating из ECCV 2026 на признаках DINOv2.
При первом использовании DINOv2 потребуется интернет
или официальный кэш torch.hub. Для более нового frozen DINOv3-S/16 baseline
примите условия Meta, клонируйте официальный репозиторий и скачайте checkpoint;
затем передайте `--arches dinov3-proto`, `--dinov3-repo` и `--dinov3-weights`.
Скрипт сам не скачивает gated weights. Опубликованные source-free CLIP методы
TIR и CoGA описаны как ориентиры, но этими runner-ами не реализованы: у них
другой протокол без source-обучения, напрямую смешивать результаты нельзя.

Параметром `--data-root` задаётся корень данных. Повторяемые `--source
NAME=PATH` и `--target NAME=PATH` переопределяют пути к split-ам. Runner сам
не скачивает данные; подготовку запускайте явно указанными скриптами.
Дополнительные data-зависимости перечислены в `requirements-data.txt`.
`--source-images-per-class 100` ограничивает source-данные на класс;
`0` использует все доступные изображения. `--force-training` игнорирует кэш
чекпойнтов, `--force-output` заменяет готовый CSV. По умолчанию выходные файлы:
`results/bscd_fsl_classification.csv` и
`results/meta_omnium_classification.csv`.
# Selected Meta Omnium configuration

Run `& .\scripts\run_meta_omnium_final.ps1` from the repository root.
Use `-DataRoot` to override the dataset path and `-Pilot` for a short timing
run. Repeating the same command resumes the corresponding CSV. The
[benchmark protocol](../benchmark_protocols.md) describes the methods,
metrics and settings.
