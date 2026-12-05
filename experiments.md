# Experiment log

This file is the run-by-run record of the project. `description.md` and `description_en.md` summarize the protocol and the current overall conclusions; this log records individual studies, their artifacts, and their limits. “Confirmed” means the result is supported by a retained CSV and/or an explicit run command in the project history. Exploratory studies with missing artifacts are identified as such; their exact scores must not be reconstructed from memory.

## Confirmed studies

### E1. Main cross-dataset LOOCV, frozen encoder, K=10

- **Question:** How do the comparison/adaptation methods perform across six held-out visual domains?
- **Protocol:** CUB, Cars, Dogs, Flowers, NABirds, Aircraft; five seeds; 50 target classes; 10 support and 10 query images per class; five source datasets train/use the shared encoder. The source checkpoints were cached, so the five seeds measure support/query and adaptation variability, not independent encoder training.
- **Methods:** ProtoNet, Linear, RelationNet, RelationGCN, BN-adapt, Nonspatial, Hyper-Pure, Hyper, CosClf, Fine-tune, Hyper-Sym.
- **Artifact:** [`results/final_loocv_k10.csv`](results/final_loocv_k10.csv)
- **Conclusion:** Hyper-Sym has the highest six-fold mean (0.8663); RelationGCN leads on Flowers. Fold-level results and limitations are in `description.md` §5.

### E2. Support-size comparison, frozen encoder, K=5/10/15

- **Question:** How does the number of support examples affect performance?
- **Protocol:** Same six datasets and 11 methods as E1, five seeds, 10 query images per class. K=5 and K=15 were launched as separate `cross_validate.py` runs. K=10 is the corrected final table from E1.
- **Artifacts:** [`results/final_loocv_k5.csv`](results/final_loocv_k5.csv), [`results/final_loocv_k10.csv`](results/final_loocv_k10.csv), [`results/final_loocv_k15.csv`](results/final_loocv_k15.csv)
- **Conclusion:** Hyper-Sym has the highest fold-averaged score at each K (0.8135, 0.8663, 0.8821); RelationGCN wins the Flowers fold at each K. These are descriptive results over six folds and five adaptation seeds.

### E3. Dedicated Hyper-Sym LOOCV, K=10

- **Command recorded by the project owner:** six datasets; only `hyper-sym`; seeds 1–5; K=10; M-per-class=10; `l4`; 2 generated kernels; 16 output channels; side learning rate `3e-4`; 5 adaptation epochs; same-domain negative ratio 0.5.
- **Originally requested output:** `results/loocv_hyper_sym.csv` (not retained after cleanup). The final consolidated comparison is in `results/final_loocv_k10.csv` and has the same Hyper-Sym method/protocol settings.
- **Conclusion:** Hyper-Sym’s per-fold results are compared against RelationGCN and other methods in E1/E2. The standalone CSV is not available to verify row-for-row identity with the consolidated run.

### E4. Fine-tuning combinations, K=10

- **Question:** Does unfreezing part of the encoder before applying each target adaptation help?
- **Protocol:** Six folds, five seeds; fine-tune `layer4` and the embedding head, up to 15 epochs with early stopping and an internal support validation split; then evaluate the selected comparison head. This is a separate protocol from E1.
- **Artifact:** [`results/final_loocv_k10_finetune.csv`](results/final_loocv_k10_finetune.csv)
- **Conclusion:** Hyper-Sym mean is 0.8577, below its frozen-encoder K=10 mean of 0.8663. Per-fold winners differ; see `description.md` §6. The separate unsuccessful end-to-end attempt is not part of this CSV.

### E5. Corrected ProtoNet K=10 table

- **Purpose:** Preserve the corrected ProtoNet values after discovering that an earlier ProtoNet column duplicated the baseline.
- **Artifact:** [`results/final_protonet_k10.csv`](results/final_protonet_k10.csv); corrected ProtoNet fields are also present in `results/final_loocv_k10.csv`.
- **Conclusion:** Use the corrected values in the final K=10 table. Do not use the superseded ProtoNet values.

### E6. Dense versus depthwise RelationGCN-style adapter, K=10

- **Question:** Could the earlier stronger RelationGCN results be due to a higher-capacity dense channel-mixing generator?
- **Protocol:** Six folds, five seeds, shared cached encoders and matching support/query samples; dense `relationgcn-full` trained for 15 epochs and compared with the corrected depthwise adapter and Hyper-Sym.
- **Artifact:** [`results/final_relationgcn_full_k10.csv`](results/final_relationgcn_full_k10.csv)
- **Conclusion:** Dense is higher than depthwise on all six folds and has a mean of 0.8689 versus 0.8322; Hyper-Sym is 0.8663. The 0.26 percentage-point mean margin over Hyper-Sym is too small to call decisive from five seeds. Dense uses roughly 153.4M generator parameters and is much slower/more memory-intensive. This is a reconstruction of the earlier design, not proof that it exactly matches the historical implementation.

### E7. Shared ResNet-18 adapters on the original LOOCV, K=5/10

- **Protocol:** CUB, Cars, Dogs, Flowers, NABirds, Aircraft; a shared source-trained ResNet-18 per held-out fold; five adaptation seeds; 50 target classes and 10 query images per class. K=5 support is nested inside K=10, with identical queries. Hyper-Sym and both RelationGCN variants use layer3. Source encoder seed is fixed at 42 within each fold.
- **Artifacts:** `results/loocv_resnet18_k5_k10.csv` and `results/loocv_resnet18_k5_k10_summary.csv`, with run and split manifests.
- **Overall pair accuracy:** At K=5, TSA leads at 0.8695 (seed-based 95% CI 0.8642–0.8748). At K=10, TSA leads at 0.8981 (0.8967–0.8995), followed by dense RelationGCN at 0.8666 (0.8568–0.8763). Dense RelationGCN reaches 0.8103 at K=5, ahead of depthwise RelationGCN (0.7824) and Hyper-Sym (0.7438). Hyper-Sym reaches 0.8218 at K=10.
- **Paired K10−K5 change:** Averaging folds within each seed gives +0.0781 for Hyper-Sym (95% CI +0.0618 to +0.0944), +0.0563 for dense RelationGCN (+0.0443 to +0.0683), and +0.0286 for TSA (+0.0236 to +0.0337). All five seed differences are positive for these methods. Baseline is identical at both K because it does not use support examples.
- **Runtime:** Dense RelationGCN averages 49.9 s at K=5 and 220.9 s at K=10, with 3.34 GB maximum reported GPU memory. Depthwise RelationGCN averages 32.97 s across K. Dense RelationGCN remains the main compute cost despite kernel mixing and feature reuse.
- **Conclusion:** More support helps Hyper-Sym and RelationGCN, while TSA remains the strongest overall method in this shared-encoder comparison. Domain winners vary. The five seeds and six domains support a descriptive comparison.

### E7. Сравнение адаптеров ResNet-18 на исходном LOOCV, K=5/10

- **Протокол:** CUB, Cars, Dogs, Flowers, NABirds, Aircraft; общий source-trained ResNet-18 для каждого исключённого домена; пять seed адаптации; 50 целевых классов и 10 query на класс. Support K=5 вложен в K=10, query одинаковы. Hyper-Sym и оба RelationGCN используют layer3. Seed encoder фиксирован на 42 для каждого фолда.
- **Артефакты:** `results/loocv_resnet18_k5_k10.csv` и `results/loocv_resnet18_k5_k10_summary.csv`, а также manifest разбиений и конфигурации запуска.
- **Средняя pair accuracy:** при K=5 лидирует TSA с 0.8695 (95% CI по seed 0.8642–0.8748). При K=10 TSA лидирует с 0.8981 (0.8967–0.8995), затем dense RelationGCN с 0.8666 (0.8568–0.8763). Dense RelationGCN достигает 0.8103 при K=5, выше depthwise RelationGCN (0.7824) и Hyper-Sym (0.7438). Hyper-Sym достигает 0.8218 при K=10.
- **Парный прирост K10−K5:** после усреднения фолдов внутри seed он составляет +0.0781 у Hyper-Sym (95% CI +0.0618…+0.0944), +0.0563 у dense RelationGCN (+0.0443…+0.0683), +0.0286 у TSA (+0.0236…+0.0337). Все пять разностей по seed положительны. Baseline одинаков при обоих K, так как support не используется.
- **Время:** dense RelationGCN занимает в среднем 49.9 с при K=5 и 220.9 с при K=10, максимум зарегистрированной GPU-памяти — 3.34 ГБ. Depthwise RelationGCN занимает в среднем 32.97 с по обоим K.
- **Вывод:** дополнительный support улучшает Hyper-Sym и RelationGCN, но TSA остаётся сильнейшим в сравнении с общим encoder. Победители различаются по доменам. Результаты описывают шесть доменов и пять seed.

### E8. Hyper-Sym layer4 comparison on matched LOOCV splits, K=5/10

- **Question:** Does using the previously selected layer4 restore Hyper-Sym performance in the shared-encoder comparison?
- **Protocol:** Same checkpoints, six held-out domains, five seeds, support/query indices, and methods as E7. Hyper-Sym uses layer4. RelationGCN remains on layer3. The full set of ten methods was rerun for a matched comparison.
- **Artifacts:** `results/loocv_resnet18_k5_k10_l4.csv` and `results/loocv_resnet18_k5_k10_l4_summary.csv`, plus run and split manifests.
- **Results:** Hyper-Sym averages 0.8143 at K=5 (seed-based 95% CI 0.8020–0.8265) and 0.8670 at K=10 (0.8591–0.8748). Relative to layer3 on the exact same splits, the paired gain is +0.0705 at K=5 (0.0602–0.0808) and +0.0451 at K=10 (0.0379–0.0524). All five seed-level fold-averaged differences are positive. TSA remains higher at 0.8689 and 0.8973, respectively.
- **Conclusion:** The lower E7 Hyper-Sym result is largely associated with changing its input from layer4 to layer3. Layer4 substantially recovers performance, while TSA remains the overall leader. These CIs describe five adaptation seeds under fixed source checkpoints.

### E8. Hyper-Sym с layer4 на совпадающих LOOCV-разбиениях, K=5/10

- **Вопрос:** Восстанавливает ли ранее выбранный layer4 результаты Hyper-Sym в сравнении с общим encoder?
- **Протокол:** Те же checkpoints, шесть целевых доменов, пять seed, support/query индексы и остальные методы, что в E7. Hyper-Sym использует layer4, RelationGCN остаётся на layer3. Для парного сопоставления повторно запущен полный набор из десяти методов.
- **Артефакты:** `results/loocv_resnet18_k5_k10_l4.csv`, `results/loocv_resnet18_k5_k10_l4_summary.csv`, manifest запуска и разбиений.
- **Результаты:** Среднее Hyper-Sym — 0.8143 при K=5 (95% CI по seed 0.8020–0.8265) и 0.8670 при K=10 (0.8591–0.8748). В парном сравнении с layer3 на тех же разбиениях прирост равен +0.0705 при K=5 (0.0602–0.0808) и +0.0451 при K=10 (0.0379–0.0524). Усреднённая по фолдам разность положительна на всех пяти seed. TSA остаётся выше со значениями 0.8689 и 0.8973.
- **Вывод:** Значительная часть снижения Hyper-Sym в E7 связана со сменой входа с layer4 на layer3. Layer4 заметно восстанавливает качество, но TSA остаётся лидером в среднем. Интервалы отражают пять seed адаптации при фиксированных source checkpoints.

## Exploratory studies and incomplete records

### X1. Hyper feature-level selection

The project contains `scripts/sweep_hyper.py --phase level`, which evaluates Hyper/Hyper-Pure at `l1`–`l4`. The project owner recalls that multiple checks led to choosing `layer4` for Hyper-Sym, while also recalling that `layer3` may have looked preferable. The corresponding sweep output was not retained during cleanup, so this log cannot confirm which architecture, seeds, exact scores, or selection criterion produced the final choice. The final cross-dataset configuration does use `l4`; see E1/E3. **Do not treat the sweep script’s existence as evidence of its results.** Re-run a controlled layer ablation and retain its raw CSV before making a stronger claim.

### X2. Hyper and side-block hyperparameter sweeps

Scripts define sweeps over architecture type, feature level, number/width of generated kernels, generator mode, learning rate, adaptation epochs, and regularization/held-out early stopping. They print aggregate results, but no raw result tables for these exploratory sweeps remain in `results/`. Execution of every phase and its selected configuration cannot be verified from the retained files. The final settings are documented in E1–E3, but should not be presented as independently reproducible sweep winners without recovering the original logs or rerunning the sweeps.

### X3. Negative-pair ratio, in-domain checks, and older LOOCV runs

Earlier artifacts existed for negative same-domain ratios 0.2/0.5/0.8, in-domain CUB/Cars, and initial K=5/10/15 and Hyper-Sym runs. Those CSVs and associated logs were removed when the results folder was cleaned. No numeric conclusions from them are included here. The current final LOOCV CSVs are the source of truth for the reported cross-domain comparisons.

### X4. End-to-end fine-tuning experiment

The project owner reports a separate unsuccessful attempt to unfreeze and train the encoder end-to-end. It was not recorded in the retained result tables and is excluded from all conclusions above. No score or detailed failure diagnosis is available in this log.

### X5. Earlier DINO-based external benchmark run, paused

This is separate from the shared-ResNet-18 run in X6. The earlier Meta Omnium classification run used DINOv2-related methods and stopped after two source seeds. Its 112 rows and deterministic episode manifest are recorded in `results/meta_omnium_classification.csv` and sidecars. These preliminary results are not part of the shared-encoder comparison.

### X6. Shared ResNet-18 external benchmark run, paused

- **Protocol:** Meta Omnium OOD classification, five source seeds, 600 episodes per target/shot block, ten shared-encoder methods. The corresponding BSCD-FSL run was queued but stopped before launch.
- **Status/artifacts:** stopped by the project owner during `SPT_Mini`, 5-shot, seed 1 at episode 520/600. The CSV contains 50 rows from five completed blocks, all from seed 1; the in-progress block is stored in `results/meta_omnium_resnet18_shared.csv.progress.json`. The CSV, config, and episode manifest are retained as `results/meta_omnium_resnet18_shared.csv` and sidecars. No final summary was produced. These partial values must not be used as benchmark conclusions. The run can be resumed with the original command and `--resume` if later approved.
- **BSCD-FSL:** no results CSV was created; the queued process was canceled before launch.

### E9. Hyper-Sym residual-scale initialization ablation on corrected ≥25-image splits

- **Question:** Does initializing the cosine-residual scale at a small nonzero value improve adaptation versus zero initialization?
- **Protocol:** Hyper-Sym only; six LOOCV domains; five adaptation seeds; K=5/10; layer4; two generated kernels; 16 output channels; five epochs; same query and nested support indices across alpha settings. Target classes are restricted to at least 25 images. The three variants use `alpha=0`, `0.01`, and `0.1`.
- **Artifacts:** `results/hypersym_alpha00_k5_k10_l4_25plus.csv`, `results/hypersym_alpha001_k5_k10_l4_25plus.csv`, and `results/hypersym_alpha01_k5_k10_l4_25plus.csv`, with manifests and run metadata.
- **Means:** alpha 0 gives 0.8120/0.8677 at K=5/10; alpha 0.01 gives 0.8092/0.8637; alpha 0.1 gives 0.8114/0.8640. Seed-level paired 95% CIs for alpha 0.1 minus zero are −0.0078 to +0.0067 at K=5 and −0.0087 to +0.0012 at K=10; for alpha 0.01 they are −0.0098 to +0.0042 and −0.0102 to +0.0021. No nonzero initialization shows a reliable gain. A zero-initialized residual still receives gradient on alpha; only the hyper-head's gradient is zero on the first optimizer update, after which alpha can activate the branch.
- **Conclusion:** The nonzero initialization hypothesis is not supported. Keep alpha initialization configurable; alpha=0 is the current empirical performance reference. This small five-seed experiment does not rule out other initial values.

### E10. Hyper-Sym pooling, schedule, and update-budget checks

- **Protocol:** Hyper-Sym only on the E9 splits, alpha=0.1, five seeds, K=5/10. Compare GAP with a 50/50 GAP/top-5 spatial blend; constant LR with a five-epoch cosine schedule; and five-epoch K=5 adaptation (160 optimizer updates) with 22 epochs (704 updates), approximately matching K=10's 705 updates over five epochs.
- **Artifacts:** `results/hypersym_gap_top5_alpha01_k5_k10_l4_25plus.csv`, `results/hypersym_cosine5_alpha01_k5_k10_l4_25plus.csv`, and `results/hypersym_k5_22epochs_update_matched_v2.csv`, with split/config manifests.
- **Results:** GAP/top-5 changes mean pair accuracy by +0.0001 at K=5 and +0.0016 at K=10; seed-level paired 95% CIs are −0.0025 to +0.0027 and −0.0020 to +0.0052. Cosine scheduling changes it by −0.0175 at K=5 (95% CI −0.0277 to −0.0073) and +0.0019 at K=10 (−0.0016 to +0.0055). Raising K=5 from 5 to 22 epochs improves the mean by +0.0085 (95% CI +0.0011 to +0.0158), but remains 0.0441 below K=10 with five epochs on the paired episodes (seed-level 95% CI for K5−K10: −0.0482 to −0.0399).
- **Conclusion:** Neither top-5 pooling nor per-epoch cosine scheduling is a reliable improvement. The K=5 update-matched run suggests the five-epoch default under-trains relative to K=10 because its pair set generates far fewer updates. Do not select epochs from target-query accuracy. Select them through a nested support validation or source-side validation, then rerun the final comparison with that fixed recipe. TSA was not rerun on the corrected ≥25-image splits, so the historical TSA scores are not an exact paired comparison for E9/E10.

### E11. Hyper-Sym K=10 adaptation-epoch sweep with ≥30-image target classes

- **Feasibility:** Every domain has at least 50 target classes with 30 or more images: CUB 100, Cars 95, Dogs 60, Flowers 51, NABirds 275, Aircraft 50. The existing 50-class protocol is feasible in every fold.
- **Protocol:** Hyper-Sym only; K=10, 10 query images/class, five seeds, layer4, alpha initialization 0.1, two generated kernels, 16 output channels, constant AdamW LR `3e-4`; compare 1/3/5/10/15 epochs. Target sampling requires at least 30 images per selected class. All five runs use the same classes, support indices, query indices, source checkpoints, and seeds.
- **Artifacts:** Raw runs `results/hypersym_k10_epochs1.csv`, `results/hypersym_k10_epochs3.csv`, `results/hypersym_k10_epochs5.csv`, `results/hypersym_k10_epochs10.csv`, and `results/hypersym_k10_epochs15.csv`; combined `results/hypersym_k10_epoch_sweep.csv`; aggregate `results/hypersym_k10_epoch_sweep_summary.csv`; each raw run has a split/config manifest.
- **Results:** Mean pair accuracy is 0.8133, 0.8546, 0.8636, 0.8680, and 0.8632 for 1/3/5/10/15 epochs. The seed-aggregated 95% CIs are respectively 0.8096–0.8170, 0.8472–0.8619, 0.8601–0.8672, 0.8638–0.8722, and 0.8572–0.8691. Ten epochs exceed five by +0.0044 (paired seed-level 95% CI +0.0020 to +0.0068); all five seed means and all six domain means improve. Fifteen epochs fall by 0.0049 relative to ten; four of five seed means fall, but the paired CI (−0.0115 to +0.0017) includes zero. Mean adaptation time rises from 9.29 s at five epochs to 17.98 s at ten and 25.57 s at fifteen; updates rise from 705 to 1,410 and 2,115.
- **Interpretation:** Ten epochs is the strongest tested setting; quality falls at fifteen, so the sweep stopped there. The median of the per-seed best settings among these tested values is ten (four seeds peak at ten; one at fifteen). These are target-query scores from an exploratory sweep; they must not be used as an unbiased final estimate after selecting epochs. Choose the recipe using source-side or nested support validation, then evaluate once on held-out target queries. The code's default remains five epochs pending that validation.

## Reporting rules

1. Keep the exact launch command, code revision, environment, seed list, and raw output CSV for every new run.
2. Mark smoke tests and failed runs separately; never pool them with five-seed final results.
3. Record whether source encoders were retrained or loaded from cache.
4. Treat the six folds as a small domain sample and the five seeds as adaptation/sampling variability when encoders are fixed.
5. When comparing architectures or feature levels, use identical folds, support/query draws, seeds, and training budgets where possible.

---

# Журнал экспериментов

Этот файл содержит записи по отдельным экспериментам. В `description.md` и `description_en.md` приведены общий протокол и сводные выводы; здесь фиксируются конкретные запуски, файлы результатов и ограничения. «Подтверждён» означает, что результат поддерживается сохранённым CSV и/или точной командой запуска из истории проекта. Для исследований без исходных таблиц это явно указано: точные оценки нельзя восстанавливать по памяти.

## Подтверждённые эксперименты

### E1. Основной междоменный LOOCV, замороженный энкодер, K=10

- **Вопрос:** Как методы сравнения и адаптации работают на шести отложенных визуальных доменах?
- **Протокол:** CUB, Cars, Dogs, Flowers, NABirds, Aircraft; пять seed; 50 целевых классов; 10 support- и 10 query-изображений на класс; общий энкодер обучался/использовался на остальных пяти датасетах. Source-чекпойнты были взяты из кэша, поэтому пять seed измеряют вариацию support/query и адаптации, а не независимого обучения энкодера.
- **Методы:** ProtoNet, Linear, RelationNet, RelationGCN, BN-adapt, Nonspatial, Hyper-Pure, Hyper, CosClf, Fine-tune, Hyper-Sym.
- **Результаты:** [`results/final_loocv_k10.csv`](results/final_loocv_k10.csv)
- **Вывод:** У Hyper-Sym наибольшее среднее по шести фолдам — 0.8663; RelationGCN лидирует на Flowers. Подробные значения по фолдам и ограничения приведены в `description.md`, §5.

### E2. Сравнение числа support-примеров, замороженный энкодер, K=5/10/15

- **Вопрос:** Как число примеров для адаптации влияет на качество?
- **Протокол:** Те же шесть датасетов и 11 методов, что в E1; пять seed и 10 query-изображений на класс. K=5 и K=15 запускались отдельными командами `cross_validate.py`; K=10 — исправленная финальная таблица из E1.
- **Результаты:** [`results/final_loocv_k5.csv`](results/final_loocv_k5.csv), [`results/final_loocv_k10.csv`](results/final_loocv_k10.csv), [`results/final_loocv_k15.csv`](results/final_loocv_k15.csv)
- **Вывод:** У Hyper-Sym наибольшее среднее по фолдам для каждого K: 0.8135, 0.8663 и 0.8821. RelationGCN выигрывает фолд Flowers при каждом K. Это описательные результаты по шести фолдам и пяти seed адаптации.

### E3. Отдельный LOOCV Hyper-Sym, K=10

- **Команда, зафиксированная владельцем проекта:** шесть датасетов; только `hyper-sym`; seed 1–5; K=10; M-per-class=10; `l4`; 2 генерируемых ядра; 16 выходных каналов; learning rate side-блока `3e-4`; 5 эпох адаптации; доля внутридоменных негативных пар 0.5.
- **Изначальный файл:** `results/loocv_hyper_sym.csv` (удалён при очистке). Финальное сводное сравнение находится в `results/final_loocv_k10.csv` и содержит Hyper-Sym с теми же настройками и протоколом.
- **Вывод:** Результаты Hyper-Sym по фолдам сопоставлены с RelationGCN и другими методами в E1/E2. Отдельного CSV больше нет, поэтому построчное совпадение со сводным запуском проверить нельзя.

### E4. Комбинации с fine-tuning, K=10

- **Вопрос:** Помогает ли размораживание части энкодера перед target-адаптацией?
- **Протокол:** Шесть фолдов, пять seed; fine-tuning `layer4` и embedding head, до 15 эпох с early stopping и внутренним разбиением support для валидации; затем обучалась/применялась выбранная голова сравнения. Протокол отличается от E1.
- **Результаты:** [`results/final_loocv_k10_finetune.csv`](results/final_loocv_k10_finetune.csv)
- **Вывод:** Среднее Hyper-Sym равно 0.8577, ниже результата с замороженным энкодером при K=10 (0.8663). Лучший метод зависит от фолда; см. `description.md`, §6. Отдельная неудачная end-to-end попытка в этот CSV не входит.

### E5. Исправленная таблица ProtoNet, K=10

- **Цель:** Сохранить корректные значения ProtoNet после обнаружения, что прежняя колонка ProtoNet дублировала baseline.
- **Результаты:** [`results/final_protonet_k10.csv`](results/final_protonet_k10.csv); исправленные поля также включены в `results/final_loocv_k10.csv`.
- **Вывод:** Для итогов K=10 использовать исправленные значения. Устаревшие значения ProtoNet не использовать.

### E6. Dense и depthwise варианты RelationGCN-подобного адаптера, K=10

- **Вопрос:** Могли ли более сильные прежние результаты RelationGCN объясняться более ёмким dense-генератором со смешиванием каналов?
- **Протокол:** Шесть фолдов, пять seed, общие кэшированные энкодеры и одинаковые support/query-разбиения; dense `relationgcn-full` обучался 15 эпох и сравнивался с исправленным depthwise-адаптером и Hyper-Sym.
- **Результаты:** [`results/final_relationgcn_full_k10.csv`](results/final_relationgcn_full_k10.csv)
- **Вывод:** Dense-вариант выше depthwise на всех шести фолдах: среднее 0.8689 против 0.8322; у Hyper-Sym — 0.8663. Преимущество над Hyper-Sym в 0.26 процентного пункта слишком мало, чтобы считать его убедительным при пяти seed. У dense-генератора около 153.4 млн параметров, он значительно медленнее и требует больше памяти. Это реконструкция прежней идеи, а не доказательство точного совпадения с исторической реализацией.

## Исследовательские запуски с неполными записями

### X1. Выбор уровня признаков Hyper

В проекте есть `scripts/sweep_hyper.py --phase level`, который сравнивает Hyper/Hyper-Pure на `l1`–`l4`. Владелец проекта помнит, что после нескольких проверок для Hyper-Sym выбрали `layer4`, хотя ему также казалось, что мог лучше выглядеть `layer3`. Таблица sweep-а при очистке не сохранилась, поэтому здесь нельзя подтвердить, какая именно архитектура и выборка seed использовались, каковы были точные оценки и критерий выбора. В финальной междоменной конфигурации используется `l4`; см. E1/E3. **Наличие sweep-скрипта само по себе не доказывает результаты sweep-а.** Для строгого вывода нужно повторить контролируемую абляцию уровней и сохранить исходный CSV.

### X2. Гиперпараметрические sweep-ы Hyper и side-блоков

Скрипты задают перебор типа архитектуры, уровня признаков, числа/ширины ядер, способа генерации, learning rate, числа эпох, регуляризации и early stopping на отложенной части support. Они печатают агрегаты, но исходные таблицы этих исследований в `results/` не сохранились. Нельзя проверить, выполнялась ли каждая фаза и по каким результатам выбирали финальную конфигурацию. Настройки E1–E3 задокументированы, однако без исходных логов их не следует называть подтверждёнными победителями sweep-а.

### X3. Доля негативных пар, внутридоменные проверки и старые LOOCV

Ранее существовали артефакты для долей внутридоменных негативов 0.2/0.5/0.8, in-domain CUB/Cars и первоначальных прогонов K=5/10/15 и Hyper-Sym. Эти CSV и связанные логи удалены при очистке. Численные выводы по ним здесь не приводятся. Для текущего междоменного сравнения источником являются финальные LOOCV CSV.

### X4. End-to-end fine-tuning

Владелец проекта сообщил об отдельной неудачной попытке разморозить и обучить энкодер end-to-end. Она не записана в сохранившихся таблицах и не входит в выводы выше. Оценка и подробная диагностика не сохранились.

### X5. Прежний классификационный прогон Meta Omnium с DINO-методами

- **Цель:** оценить методы проекта по классификационным протоколам двух внешних benchmark-ов: BSCD-FSL (5-way, 5/20/50-shot, 15 query на класс, 600 эпизодов) и Meta Omnium OOD classification (5-way variable 1–5-shot и 5-shot, пять query на класс, 600 задач на target/настройку).
- **План запуска:** `scripts/run_bscd_fsl.py` и `scripts/run_meta_omnium.py`, пять source-training seed, одинаковый manifest эпизодов для сравниваемых методов; команды и оговорки приведены в `scripts/README.md` и `benchmark_protocols.md`.
- **Статус:** данные подготовлены в `data/`; DINOv2-S/14 и ResNet18 checkpoint доступны локально. По просьбе владельца Meta Omnium сейчас остановлен после двух полных source seed. В CSV сохранены 112 строк (16 target/shot/seed блоков × 7 методов), и восстановлен детерминированный manifest. Runner поддерживает `--resume`: завершённые блоки будут пропущены, следующие seed продолжат прогон. BSCD-FSL ещё не стартовал.
- **Протокол и оговорки:** 600 фиксированных локально сэмплированных задач на target/shot, общих для архитектур и пяти seed; это независимая переоценка, а не официальный evaluator. Для Hyper-Sym включено кэширование замороженных признаков; при 5- и 20-shot берутся все положительные пары, при 50-shot не более 250 положительных пар на класс и сбалансированное число отрицательных. Все support-изображения остаются доступны на этапе классификации query. Это ограничение вычислений и вариант адаптации, который нужно явно указывать. CropDiseases — детерминированная стратифицированная выборка из публичного PlantVillage зеркала на 43,456 изображений, а не исходный опубликованный image-list split. Остальные split-ы подготовлены по доступным опубликованным спискам/архивам; ChestX содержит 25,848 изображений семи классов, включая Pneumothorax.
- **Предварительные результаты Meta Omnium:** macro mean по четырём OOD target и двум завершённым seed: 5-shot — DINOv2 ProtoNet 95%, VPG 95%, cosine classifier 83%, Hyper-Sym 76%, baseline 75%; variable 1–5-shot — DINOv2 ProtoNet 92%, VPG 92%, cosine classifier 77%, Hyper-Sym 72%, baseline 71%. Это только ранний ориентир на двух из пяти seed и независимых локально сэмплированных эпизодах; финальные выводы отложены до полного запуска. CSV smoke-прогонов не входят в основные результаты.
- **Артефакты:** [`results/meta_omnium_classification.csv`](results/meta_omnium_classification.csv), [`results/bscd_fsl_classification.csv`](results/bscd_fsl_classification.csv) (будет создан после завершения Meta Omnium), manifests `.episodes.json`, команды в `scripts/README.md`. Внешние ориентиры: [официальный протокол BSCD-FSL](https://www.learning-with-limited-labels.com/challenge), [данные и split-ы Meta Omnium](https://github.com/edi-meta-learning/meta-omnium).

### X6. Внешний benchmark с общим ResNet-18, остановлен

- **Протокол:** классификация OOD в Meta Omnium, пять source seed, 600 эпизодов на блок target/shot, десять методов с общим encoder. Запуск BSCD-FSL был поставлен в очередь, но остановлен до старта.
- **Статус и артефакты:** по просьбе владельца процесс остановлен на `SPT_Mini`, 5-shot, seed 1, эпизод 520/600. CSV содержит 50 строк из пяти завершённых блоков, все на seed 1; состояние текущего блока сохранено в `results/meta_omnium_resnet18_shared.csv.progress.json`. CSV, конфигурация и manifest эпизодов сохранены в `results/meta_omnium_resnet18_shared.csv` и sidecar-файлах. Итоговая сводка не создавалась; эти частичные значения нельзя использовать как результаты benchmark-а. Если владелец позже решит продолжить, запуск можно возобновить исходной командой с `--resume`.
- **BSCD-FSL:** CSV с результатами не создавался; ожидавший запуска процесс отменён.

### E9. Абляция инициализации residual scale Hyper-Sym на исправленных split-ах с ≥25 изображениями

- **Вопрос:** Улучшает ли адаптацию малое ненулевое начальное значение масштаба cosine-residual по сравнению с нулём?
- **Протокол:** Только Hyper-Sym; шесть LOOCV-доменов; пять seed адаптации; K=5/10; layer4; два генерируемых ядра; 16 выходных каналов; пять эпох; одинаковые query и вложенные support-разбиения для alpha. Для целевых классов оставлены только классы минимум с 25 изображениями. Проверены `alpha=0`, `0.01`, `0.1`.
- **Артефакты:** `results/hypersym_alpha00_k5_k10_l4_25plus.csv`, `results/hypersym_alpha001_k5_k10_l4_25plus.csv`, `results/hypersym_alpha01_k5_k10_l4_25plus.csv` и manifests/config sidecar.
- **Средние:** alpha 0 даёт 0.8120/0.8677 при K=5/10; alpha 0.01 — 0.8092/0.8637; alpha 0.1 — 0.8114/0.8640. Парные seed-level 95% ДИ для alpha 0.1 минус ноль равны −0.0078…+0.0067 при K=5 и −0.0087…+0.0012 при K=10; для alpha 0.01 — −0.0098…+0.0042 и −0.0102…+0.0021. Надёжного выигрыша ненулевое значение не показало. При alpha=0 градиент самого alpha всё равно есть; только градиент весов Hyper-head равен нулю на первом обновлении, после чего alpha может активировать ветку.
- **Вывод:** Гипотеза о пользе ненулевой инициализации не подтвердилась. Оставить alpha настраиваемым; alpha=0 — текущая эмпирическая точка сравнения. Небольшой эксперимент на пяти seed не исключает другие начальные значения.

### E10. Проверки pooling, scheduler и бюджета обновлений Hyper-Sym

- **Протокол:** Только Hyper-Sym на split-ах E9, alpha=0.1, пять seed, K=5/10. Сравнены GAP с комбинацией 50/50 GAP и top-5 spatial pooling; постоянный LR с cosine scheduler на пять эпох; адаптация K=5 за пять эпох (160 обновлений) и за 22 эпохи (704 обновления), что примерно соответствует K=10 за пять эпох (705 обновлений).
- **Артефакты:** `results/hypersym_gap_top5_alpha01_k5_k10_l4_25plus.csv`, `results/hypersym_cosine5_alpha01_k5_k10_l4_25plus.csv`, `results/hypersym_k5_22epochs_update_matched_v2.csv`, а также split/config manifests.
- **Результаты:** GAP/top-5 меняет среднюю pair accuracy на +0.0001 при K=5 и +0.0016 при K=10; парные seed-level 95% ДИ равны −0.0025…+0.0027 и −0.0020…+0.0052. Cosine scheduler меняет результат на −0.0175 при K=5 (95% ДИ −0.0277…−0.0073) и +0.0019 при K=10 (−0.0016…+0.0055). Увеличение K=5 с 5 до 22 эпох повышает среднее на +0.0085 (95% ДИ +0.0011…+0.0158), но уступает K=10 с пятью эпохами на 0.0441 на парных эпизодах (seed-level 95% ДИ K5−K10: −0.0482…−0.0399).
- **Вывод:** Ни top-5 pooling, ни cosine scheduler по эпохам не являются надёжным улучшением. Update-matched K=5 предполагает, что пять эпох дают ему меньше обучения, чем K=10: его пары создают существенно меньше обновлений. Не выбирать число эпох по target-query accuracy. Использовать внутреннюю валидацию внутри support или source-side validation, затем повторить финальное сравнение с зафиксированной настройкой. TSA не перезапускался на исправленных split-ах ≥25 изображений, поэтому исторические TSA-значения не дают точного парного сравнения для E9/E10.

### E11. Sweep числа эпох адаптации Hyper-Sym при K=10 и ≥30 изображениях в классе

- **Возможность:** Во всех доменах есть не менее 50 target-классов с 30+ изображениями: CUB — 100, Cars — 95, Dogs — 60, Flowers — 51, NABirds — 275, Aircraft — 50. Прежний протокол на 50 классов выполним для каждого фолда.
- **Протокол:** Только Hyper-Sym; K=10, 10 query на класс, пять seed, layer4, alpha init 0.1, два генерируемых ядра, 16 выходных каналов, AdamW с постоянным `lr=3e-4`; сравнивались 1/3/5/10/15 эпох. Для target-класса требовалось минимум 30 изображений. Все пять запусков используют одинаковые классы, support/query индексы, source-checkpoint и seed.
- **Артефакты:** Исходные запуски `results/hypersym_k10_epochs1.csv`, `results/hypersym_k10_epochs3.csv`, `results/hypersym_k10_epochs5.csv`, `results/hypersym_k10_epochs10.csv`, `results/hypersym_k10_epochs15.csv`; общая таблица `results/hypersym_k10_epoch_sweep.csv`; сводка `results/hypersym_k10_epoch_sweep_summary.csv`; у каждого исходного прогона есть split/config manifest.
- **Результаты:** Средняя pair accuracy равна 0.8133, 0.8546, 0.8636, 0.8680, 0.8632 для 1/3/5/10/15 эпох. 95% ДИ по seed-level средним: 0.8096–0.8170, 0.8472–0.8619, 0.8601–0.8672, 0.8638–0.8722, 0.8572–0.8691. Десять эпох выше пяти на +0.0044 (парный seed-level 95% ДИ +0.0020…+0.0068); средние улучшились у всех пяти seed и всех шести доменов. При 15 эпохах результат снизился на 0.0049 относительно 10; он упал у четырёх из пяти seed, но парный ДИ (−0.0115…+0.0017) включает ноль. Среднее время адаптации выросло с 9.29 с при пяти эпохах до 17.98 с при десяти и 25.57 с при пятнадцати; обновления выросли с 705 до 1 410 и 2 115.
- **Интерпретация:** Десять эпох — лучший из проверенных вариантов; при 15 качество снизилось, поэтому sweep остановлен. Медиана лучшего значения по пяти seed среди проверенных настроек равна 10 (четыре seed имеют максимум при 10, один — при 15). Это target-query оценки поискового эксперимента; выбирать по ним финальное число эпох — значит подстроиться под тестовые query. Настройку нужно выбрать по source-side либо вложенной support-валидации и затем один раз оценить на отложенных target query. Пока код сохраняет пять эпох по умолчанию.

### E12. Оценка query через профили сходства с support-классами

- **Вопрос:** Поможет ли сравнивать два query по косинусному сходству их score-векторов относительно всех support-классов?
- **Протокол:** Hyper-Sym, K=10, 10 query на класс, шесть LOOCV-доменов, пять seed, layer4, 10 эпох, те же source checkpoint и классы/support/query, что в E11. Для каждого класса усреднялись замороженные pooled-вектор и карта support-признаков; Hyper-Sym оценивал query относительно каждого class prototype, а полученные векторы из 50 оценок сравнивались cosine similarity. В evaluator использовались те же пять positive и пять negative query-пар на класс и та же RNG-последовательность, что в прямом pair evaluator.
- **Артефакты:** `results/hypersym_k10_support_profile_matched.csv` и manifest. Первоначальный `results/hypersym_k10_support_profile.csv` использовал все query-пары и потому не сравним с прямой оценкой по подвыборке; его не используем для вывода.
- **Результат:** Среднее profile pair accuracy — 0.8382 против 0.8680 у прямого score; paired разность −0.0298. 95% кластерный интервал по шести средним fold: −0.0357…−0.0240; все шесть доменов ниже.
- **Вывод:** Для этой pair-accuracy метрики переход к векторам support-классов ухудшает результат примерно на 3 п.п. Профиль всё ещё может быть отдельным классификационным scorer-ом, но он не улучшает текущую парную постановку.

### E13. Компактный динамический блок с проекцией layer4

- **Протокол:** Два одинаковых варианта Hyper-Sym: замороженный layer4 проецируется 1×1 свёрткой с 512 до 32 каналов; два ref-conditioned ядра 3×3 дают суммарно 32 динамических канала, после чего применяется GAP и малый MLP. В `compact-noskip` динамический выход напрямую поступает в голову; в `compact` он добавляется к проецированным признакам с обучаемым residual scale, начатым с 0.1. Шесть доменов, K=10, пять seed, те же E11 эпизоды, 10 эпох.
- **Артефакты:** `results/hypersym_k10_compact_variants.csv` и manifest.
- **Результаты:** `compact-noskip` — 0.8603 (разность с обычным Hyper-Sym −0.0077; 95% кластерный CI −0.0159…+0.0004). `compact` со skip — 0.8392 (−0.0288; CI −0.0530…−0.0047). Пять seed в каждом из шести fold. У no-skip варианта в среднем 341 тыс. обучаемых параметров против 4.89 млн и 6.5 с на fold/seed против 18.0 с у исходной модели; средний peak memory — 776 против 871 MiB. Измерения времени и памяти зависят от кэша и порядка запуска.
- **Вывод:** Residual skip с этой инициализацией ухудшил точность и не рекомендуется. Компактный no-skip даёт полезную экономию размера примерно в 14 раз и времени адаптации примерно в 2.7 раза при возможном небольшом снижении качества; верхняя граница кластерного интервала почти нулевая. Это разумный optional fast-вариант, но не основание заменять основную модель.

### E14. Source-предобучение генератора и головы

- **Вопрос:** Улучшится ли Hyper-Sym, если до target support адаптации сначала обучить генератор/голову на парах source-классов fold-а?
- **Протокол:** Для каждого held-out домена использовались только пять source train splits данного LOOCV fold. Frozen ResNet18 не обновлялся; адаптер получал 200 source-pair optimizer updates, после чего проходил стандартные 10 эпох target support адаптации. Проверены K=10, шесть доменов и те же пять seed и target episodes, что в E11. Source adapter предобучался один раз на fold и затем использовался всеми пятью target seed.
- **Артефакты:** `results/hypersym_k10_source_pretrained.csv`, manifest, а также source adapter weights/metadata `runs/loocv_resnet18_k5_k10/hyper_adapter_loo_*_steps200_l4.*`.
- **Результат:** Среднее 0.8664 против 0.8680 у стандартного старта; paired разность −0.0017, 95% кластерный CI по шести fold −0.0055…+0.0022. Выигрыш наблюдался на Dogs и NABirds, снижение — на остальных четырёх доменах. Предобучение добавляло около 45 с на fold, то есть примерно 9 с при усреднении по пяти target seed.
- **Вывод:** 200 source updates не дали устойчивого улучшения. Не включать такой этап в стандартный pipeline без отдельной настройки числа source updates и регуляризации.

### E15. Дополнительная layer3 ветвь рядом с layer4

- **Протокол:** К исходной layer4 Hyper-Sym добавлена вторая reference-conditioned динамическая ветвь с замороженной layer3 картой, проецируемой 256→32 каналов. Ветки используют отдельные генератор и голову; их logits складываются с обучаемым масштабом второй ветви, начатым с 0.1. Использованы те же E11 folds, классы, support/query, K=10, пять seed и 10 эпох.
- **Артефакты:** `results/hypersym_k10_multiscale_l3.csv` и manifest.
- **Результат:** Среднее 0.8670 против 0.8680; paired разность −0.0011, 95% кластерный CI −0.0028…+0.0007. Среднее число обучаемых параметров выросло с 4.89 до 5.22 млн, время адаптации — с 18.0 до 24.1 с на fold/seed.
- **Вывод:** Дополнительная layer3 ветвь в этой конфигурации не улучшила качество, но добавила около трети ко времени адаптации. Пока её не стоит включать в основную архитектуру.

- **Общий итог E12–E15:** Ни один вариант не показал убедительного прироста над обычным Hyper-Sym. Наиболее оправданный для дальнейшей работы — компактный no-skip вариант, если важна скорость/память; по качеству оставить стандартную layer4-модель. Следующий полезный шаг — выбирать эпохи и параметры по source-side или вложенной support validation, а затем проверять один заранее зафиксированный вариант на target query.

### E16. Перестановка reference-conditioned ядер Hyper-Sym

- **Вопрос:** Насколько pair score зависит от того, что ядра порождены именно своим query-референсом?
- **Протокол:** Hyper-Sym адаптировался обычным образом на support. На тех же 30 K=10 query-эпизодах считались одинаковые положительные и отрицательные query-пары в трёх режимах: ядро каждого query; ядро первого support-примера того же класса; ядро первого support-примера случайного другого класса. Cosine residual и карта candidate оставались прежними, направление свёртки усреднялось симметрично. Метки использовались только для этой диагностической перестановки, поэтому same-class условие не является deployable методом.
- **Артефакты:** `results/hypersym_k10_kernel_permutation.csv` и manifest. `pair_accuracy` — собственные query-ядра; дополнительные столбцы содержат same-class и other-class условия.
- **Результат:** Собственные ядра дали 0.8680, что совпало с контрольной оценкой E11. Ядра support-примера того же класса дали 0.9177, paired прирост +0.0496 с 95% кластерным CI +0.0378…+0.0615. Ядра другого класса дали 0.5357, изменение −0.3324 с CI −0.3954…−0.2693. Эффект одного класса наблюдался во всех шести доменах.
- **Интерпретация:** Адаптированные support-ядра содержат полезную информацию о классе, но генерация ядер из query не воспроизводит ту же полезную параметризацию. Резкое падение для чужого класса также показывает, что ядра реально влияют на score. Это oracle-диагностика с использованием query labels для выбора условия и не оценка нового deployable алгоритма.

### E17. Пространственный descriptor layer4 на входе генератора

- **Гипотеза:** Глобальный GAP-вектор теряет расположение сильных откликов. Передав генератору ещё и компактную 2×2 карту layer4, можно улучшить query-conditioned ядра.
- **Протокол:** Исходный 512D GAP-вектор конкатенировался с 64 числами из layer4 после обучаемой проекции 512→16 и adaptive average pooling 2×2. Остальные части Hyper-Sym оставались прежними. Шесть LOOCV-доменов, K=10, те же пять seed и эпизоды E11, 10 эпох адаптации.
- **Артефакты:** `results/hypersym_k10_spatial_context.csv` и manifest.
- **Результат:** Среднее 0.8681 против 0.8680 у исходной модели. Paired разность +0.0001; 95% кластерный CI −0.0040…+0.0041. Среднее время адаптации — 18.8 с против 18.0 с; число обучаемых параметров выросло примерно на 10 тысяч.
- **Вывод:** Spatial context в этой конфигурации не улучшил query-conditioned генерацию. Вместе с E16 это больше поддерживает гипотезу о проблеме обобщения генератора на query, чем нехватки пространственной информации в его входе.

## Правила дальнейшей отчётности

1. Для каждого запуска сохранять точную команду, ревизию кода, окружение, список seed и исходный CSV.
2. Smoke-тесты и неудачные запуски записывать отдельно; не объединять их с финальными результатами по пяти seed.
3. Фиксировать, переобучались ли source-энкодеры или загружались из кэша.
4. Интерпретировать шесть фолдов как небольшую выборку доменов, а пять seed при фиксированных энкодерах — как вариацию адаптации и выборки.
5. При сравнении архитектур и уровней признаков по возможности использовать одинаковые фолды, support/query-разбиения, seed и бюджеты обучения.

### E18. Proto-Routed Hyper-Sym

- **Вопрос:** помогает ли маршрутизация динамического ядра по ближайшему support-прототипу относительно обычного Hyper-Sym и прототипного baseline?
- **Протокол:** K=10, 10 query на класс, 50 target-классов с минимум 30 изображениями, шесть LOOCV-доменов, пять seed; ResNet-18 layer4, два генерируемых ядра, 16 выходных каналов, alpha init 0.1, десять эпох адаптации. Использованы те же support/query разбиения и source checkpoints, что в E11. Маршрутизация реализована в [proto_routed_hyper.py](scripts/proto_routed_hyper.py).
- **Метрики:** в E18 основное сравнение было по pair accuracy; top-1 также сохранена. E29 позже добавил общую top-1 оценку основных адаптеров, но не включал PR-Hyper и использовал свежие допустимые split-ы; поэтому top-1 из E18 нельзя трактовать как парную разность с E29. Pair accuracy E18 у prototype-router рассчитана по сходству профилей класса; у Hyper-Sym и PR-Hyper — по прямой симметричной оценке пары.
- **Результаты по средней pair accuracy, усреднённой сначала по доменам внутри каждого seed:** Hyper-Sym — 0.8680 (seed-level 95% CI 0.8638–0.8722), PR-Hyper — 0.8173 (0.8049–0.8297), prototype-router — 0.7045 (0.6981–0.7110). Парная seed-level разность PR-Hyper−Hyper-Sym равна −5.07 п.п. (95% CI −6.28…−3.87 п.п.); PR-Hyper−prototype-router: +11.28 п.п. (+9.71…+12.85 п.п.). По top-1 соответственно получено 0.4615 (0.4579–0.4651), 0.3681 (0.3594–0.3769) и 0.4049 (0.3983–0.4114). Парная top-1 разность PR-Hyper−Hyper-Sym: −9.33 п.п. (−10.43…−8.23 п.п.), PR-Hyper−prototype-router: −3.67 п.п. (−4.45…−2.90 п.п.). Интервалы парных разностей считаются по пяти seed после усреднения шести фиксированных доменов. Доменная разбивка с CI хранится в summary CSV.
- **Контроль воспроизводимости:** записаны все 90 ожидаемых строк (6 × 5 × 3); manifest эпизодов и checkpoint hashes полностью совпали с E11, а pair accuracy метода `hyper-sym-classification` совпала с E11 до точности сохранённых значений (максимальная разница 0).
- **Вывод:** на этой выборке PR-Hyper уступает Hyper-Sym по pair accuracy и top-1. Он повышает pair accuracy относительно прототипного router, но уступает ему по top-1. Пока результат не поддерживает PR-Hyper как улучшение; для выбора архитектуры нужен общий запуск остальных методов с top-1 и единым энкодером/эпизодами.
- **Артефакты:** [`results/proto_routed_hyper_k10.csv`](results/proto_routed_hyper_k10.csv), [`results/proto_routed_hyper_k10_summary.csv`](results/proto_routed_hyper_k10_summary.csv), парные разности [`results/proto_routed_hyper_k10_paired_summary.csv`](results/proto_routed_hyper_k10_paired_summary.csv), sidecar manifests `.manifest.json` и `.run.json`.

### E19. Классификация с ядром каждого support-класса

На 30 эпизодах E18 при K=10 каждый класс получает средний cosine score до
своих support-примеров плюс отклик query на ядро первого примера класса,
умноженный на обученный alpha. При выборе класса оцениваются все 50 ядер.
Для диагностики записываются top-1 и top-3 ближайших прототипов. Pair accuracy
относится к исходному симметричному сравнению PR-Hyper с жёсткой маршрутизацией.
Артефакт: `results/class_kernel_hyper_k10.csv`.

### E20. LOOCV с общей оценкой accuracy@1

Шесть доменов, пять seed, 50 классов, 10 query на класс и K=5/10/15.
Список классов, query и исходные checkpoints взяты из E11. K=5 использует
префикс support из E11. Для K=15 support дополняется пятью изображениями
того же класса из оставшихся изображений. У всех методов одинаковые эпизоды.
У baseline-методов pair accuracy считается по косинусу профилей оценок классов.
У Hyper-Sym и вариантов с динамическими ядрами она считается по прямой
оценке пары. Основная общая метрика сравнения — accuracy@1.
В список методов включён Hyper-Sym под именем `hyper-sym-classification`, поэтому он получает и accuracy@1, и pair accuracy на общих эпизодах.

**Статус:** прогон остановлен и не завершён. В частичном CSV 305 строк из 1 170. Его нельзя использовать как полную сводку по K или архитектурам. Процесс продолжал работать после остановки оболочки. NVIDIA в WDDM не показала PID в обычном запросе, но системная проверка выявила дочерний Python PID 81140 от запуска с `--force-output` и родительский launcher PID 69236. После завершения этих двух процессов занятость GPU упала с 11,3 ГиБ и 99% загрузки до 634 МиБ и 5%. В этом запуске лимит support-пар был `0` (без ограничения) для RelationNet и RelationGCN. Dense RelationGCN достигал пика 4,27 ГиБ и занимал около 1 600 секунд на fold/seed при K=15. Runner исправлен на лимит 25 пар на класс. Для финальной таблицы нужен свежий запуск с этой конфигурацией. Частичные строки и sidecar сохраняются для диагностики.

Артефакт частичного запуска: `results/loocv_classification_k5_k10_k15.csv`.

**Результат E19.** Все 30 эпизодов завершены. Средняя accuracy@1 составила
28,03% (95% ДИ 25,88–30,18%), против 36,81% у PR-Hyper, 40,49% у ближайшего
прототипа и 46,15% у Hyper-Sym. Маршрутизатор показал 40,49% top-1 и 60,72%
top-3. Pair accuracy 81,73% совпала с E18, поскольку правило оценки пар
сохранено. Перенос веса alpha из парной адаптации и сравнение откликов
одиночных доноров по всем классам не улучшили классификацию.
Сводка: `results/class_kernel_hyper_k10_summary.csv`.

### E21. Адаптация Hyper-Sym с классификационной потерей на support

Контроль — `hyper-sym-classification` из E18. Шесть тех же доменов, пять seed, K=10, 50 классов, 10 эпох и 1410 обновлений AdamW. На каждой эпохе каждый класс случайно делится на восемь опорных и два отложенных support-изображения. У десяти случайных классов берётся по одному отложенному изображению. Для каждого из них вычисляется cross-entropy по 50 классам на среднем симметричном сходстве с восемью примерами класса (температурный множитель 5). Градиент добавляется с весом 1 к одному из обычных обновлений BCE. Вес и частота зафиксированы до просмотра результатов без подбора на доменах. Это 100 дополнительных классификационных примеров за эпизод. Число обновлений совпадает с E18, вычислительная стоимость адаптации выше. Расчёт по 16 парам за раз ограничивает память. Истинные query используются только при оценке.

Исходные результаты: [CSV](results/hypersym_episodic_ce_k10.csv). Контроль: [E18](results/proto_routed_hyper_k10.csv).

**Результат E21.** Все 30 эпизодов завершены, их manifest полностью совпадает с контрольным E18. Средняя top-1 accuracy составила 42,10% против 46,15% у Hyper-Sym. Парная разность по seed после усреднения шести доменов равна −4,05 п.п. (95% CI −4,64…−3,45). Pair accuracy составила 85,72% против 86,80%, разность −1,08 п.п. (95% CI −1,66…−0,51). Интервалы отражают пять seed при фиксированных доменах. Дополнительная классификационная потеря при заданном весе 1 ухудшила обе метрики. Эту настройку не следует переносить в общий LOOCV.

Парная сводка: [results/hypersym_episodic_ce_k10_paired_summary.csv](results/hypersym_episodic_ce_k10_paired_summary.csv). Стандартная summary с доменными интервалами: [results/hypersym_episodic_ce_k10_summary.csv](results/hypersym_episodic_ce_k10_summary.csv).

### E22. Диагностика вклада динамической головы Hyper-Sym

Повторно адаптирован Hyper-Sym на 30 тех же эпизодах E18 (шесть доменов,
пять seed, K=10, 50 классов и 10 query на класс). Для каждого query сравнивались
прототипные cosine-оценки из замороженного embedding head и полные оценки
Hyper-Sym. Разность логитов равна обученному `alpha`, умноженному на средний
симметричный отклик динамической головы. Query не использовались при адаптации.
Это проверяет добавочную пользу головы в инференсе при фиксированных весах
эпизода; это не сравнение с отдельно обученным классификатором.

**Результат.** Cosine-only top-1 — 31,0%, полный Hyper-Sym — 46,4%; средняя
парная прибавка по seed после усреднения доменов — +15,41 п.п. (95% CI
+14,47…+16,34 п.п.). Голова изменила предсказание у 63,5% query; исправила
3 278 ошибок и внесла 967 новых, то есть чистая прибавка составила 2 311
правильных query из 15 000. Средний alpha после адаптации — 0,195. Положительный
эффект был во всех доменах: +10,56…+22,24 п.п.; наименьший — Aircraft,
наибольший — Flowers. Полный top-1 повторного прогона (46,40%) отличается от
сохранённого контроля E18 (46,15%) на 0,25 п.п.; поэтому это согласованная
диагностика, но не побитовое воспроизведение адаптированных весов E18. Cosine-only
вариант использует тот же замороженный ResNet и его обученный embedding head,
а не заново обученный cosine-классификатор.

Артефакты: [query-level CSV](results/hypersym_head_contribution_k10.csv),
[сводка по эпизодам](results/hypersym_head_contribution_k10_summary.csv),
[общая сводка и CI](results/hypersym_head_contribution_k10_summary_overall.json);
скрипты повтора и агрегации —
[`scripts/analyze_hypersym_head_contribution.py`](scripts/analyze_hypersym_head_contribution.py)
и [`scripts/summarize_hypersym_head_contribution.py`](scripts/summarize_hypersym_head_contribution.py).

### E23. Диагностический sweep масштаба динамической добавки

Использованы те же 30 адаптированных Hyper-Sym эпизодов E18. Для каждого
query сохранены cosine logits и необработанные logits динамической головы;
после адаптации оценивалась формула `cosine + s × alpha × head` для
`s ∈ {0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3}`. Переобучения/адаптации модели
для каждого значения `s` не было. Эта post-hoc проверка использует query labels
для измерения качества, поэтому значения служат только диагностикой и
недопустимы для выбора масштаба итогового метода.

**Результат.** Максимальное среднее оказалось при `s=0.5`: 47,07% top-1;
при `s=0.75` — 46,87%, при исходном `s=1` — 46,40%. При `s=0.5` прибавка
относительно `s=1` равна +0,67 п.п. (парный 95% CI −0,03…+1,37), а при
`s=0.75` — +0,47 п.п. (+0,10…+0,84). При `s=0.5` и `s=0.75` средняя
accuracy повысилась во всех шести доменах; при более сильном масштабе от 1.25
качество постепенно падало. Поскольку масштабы просмотрены на тех же target
query, даже непересекающий ноль интервал для `s=0.75` не является независимым
подтверждением выигрыша. Это указывает на проверяемую гипотезу, что вклад
динамической головы при инференсе немного переусилен, но не подтверждает
улучшенную конфигурацию.

Артефакты: [логиты эпизодов](results/hypersym_head_logits_k10.pt),
[результаты sweep](results/hypersym_alpha_scale_k10.csv),
[описание протокола sweep](results/hypersym_alpha_scale_k10.csv.json),
[повторный query-level экспорт](results/hypersym_head_logits_recheck_k10.csv).
Повторный экспорт также воспроизвёл адаптацию E22 на всех 30 эпизодах;
class logits сохранены, чтобы дальнейшие проверки масштабов не требовали новой
адаптации. Скрипт анализа —
[`scripts/sweep_hypersym_alpha_scale.py`](scripts/sweep_hypersym_alpha_scale.py).

### E24. Выбор масштаба на отдельной части support, 10 seed

Для каждого из 60 эпизодов (шесть фолдов × seed 1–10, K=10, 50 классов)
support-набор каждого класса детерминированно делился на 8 примеров для
адаптации и 2 отдельных support-примера для выбора масштаба. Hyper-Sym
адаптировался 10 эпох на восьми примерах; эти два calibration-примера не
входили в пары обучения. По top-1 на 100 calibration-изображениях выбирался
масштаб из сетки 0,0–2,0 с шагом 0,1 плюс 2,5 и 3,0; при равенстве выбиралось
значение ближе к 1. Query использовались только для итоговой оценки. При
инференсе query оценивались относительно всех десяти support-примеров класса.
Сравнения фиксированных масштабов выполнялись на том же адаптированном
моделе, поэтому парные разности контролируют влияние его весов.

**Результат выбора по support.** На всех десяти seed per-episode выбор дал
42,34% top-1 против 42,27% при фиксированном масштабе 1; парная разность
+0,07 п.п. (95% CI −0,18…+0,32). На новых query-разбиениях seed 6–10 оба
варианта получили 41,61%; парная разность 0,00 п.п. (95% CI −0,51…+0,51).
Выбранные масштабы сильно различались (0,1–3,0; медиана 0,9), поэтому
калибровка по двум support-примерам на класс не даёт устойчивого переноса на
query.

**Фиксированный масштаб 0,5.** На новых seed 6–10 он дал 42,41% против 41,61%
при масштабе 1: +0,81 п.п. (парный 95% CI +0,33…+1,28). По доменам разности
на этих seed составили Aircraft +0,48, Cars +0,60, CUB +1,40, Dogs +0,88,
Flowers +1,72 и NABirds −0,24 п.п. Значение 0,5 было замечено при предыдущем
просмотре query seed 1–5, а затем оценено на новых seed 6–10; это отдельная
отложенная проверка, но не полностью независимая preregistered репликация.
Кроме того, здесь адаптер обучался на восьми, а не десяти support-примерах;
сравнивать эти абсолютные значения напрямую с E18 (46,15%) нельзя.

**Вывод.** Увеличение сетки и 10 seed не сделали per-episode калибровку
надёжной: два отложенных support-изображения на класс дают шумный выбор.
Фиксированный масштаб 0,5 выглядит перспективнее, в том числе на новых
query seed, но для финального вывода нужна дополнительная проверка на
независимых эпизодах и, желательно, source-side validation, не использующая
target query. До неё основной Hyper-Sym остаётся с исходной настройкой.

Артефакты: [60 query-эпизодов](results/hypersym_support_calibration_k10_10seeds.csv),
[результаты выбора по support для каждого масштаба](results/hypersym_support_calibration_k10_10seeds_validation.csv),
[сводка с парными CI и разбиением seed 1–5 / 6–10](results/hypersym_support_calibration_k10_10seeds_summary.json),
[runner](scripts/run_hypersym_support_calibration.py) и
[суммаризатор](scripts/summarize_hypersym_support_calibration.py).

### E25. Фиксированные масштабы на десяти новых seed, полный K=10

Проверены десять новых seed 11–20 на шести LOOCV-фолдах. В отличие от E24,
все 10 support-примеров каждого класса использовались для адаптации Hyper-Sym
(10 эпох, layer4, 2 ядра × 16 каналов). На тех же query сравнивались заранее
зафиксированные масштабы 0,5 и 1 как основная парная проверка; 0 и 0,75
сохранены как дополнительные сравнения. Query не использовались для подбора
масштаба. Seed 1–5 ранее использовались как development при диагностическом
sweep, а seed 11–20 — новые query-разбиения; seed 6–10 не включены, поскольку
их query уже анализировались в E24 с другой адаптацией.

**Результат.** По 10 новым seed средняя top-1 при масштабе 0,5 равна 45,42%,
при масштабе 1 — 45,10%. Парная разность +0,32 п.п., 95% CI −0,02…+0,67:
интервал немного включает ноль, поэтому преимущество 0,5 не подтверждено.
Дополнительный масштаб 0,75 дал 45,39%; разность с 1 равна +0,29 п.п.
(95% CI +0,16…+0,41). Этот небольшой эффект вторичен, а интервалы условны
для шести фиксированных доменов и десяти seed. По фолдам прирост 0,5 составил
Aircraft −0,24, Cars +0,32, CUB +1,08, Dogs +0,04, Flowers +0,92 и NABirds
−0,18 п.п.; эффект сосредоточен главным образом на CUB и Flowers.

**Вывод.** На новых seed масштаб 0,5 остаётся лучшим по средней точечной
оценке среди непосредственно сравниваемых 0,5 и 1, но его CI включает ноль.
Пока нет основания менять стандарт Hyper-Sym с 1 на 0,5. Небольшой общий
выигрыш при 0,75 требует отдельного заранее фиксированного подтверждения.

Артефакты: [60 строк по фолдам и seed](results/hypersym_alpha_scale_k10_seeds11_20.csv),
[manifest разбиений и checkpoints](results/hypersym_alpha_scale_k10_seeds11_20.csv.manifest.json),
[сводка с CI](results/hypersym_alpha_scale_k10_seeds11_20_summary.json),
[runner](scripts/run_hypersym_fixed_scale_seeds.py) и
[суммаризатор](scripts/summarize_hypersym_fixed_scale_seeds.py).

### E26. Подтверждение масштаба 0,75 на новых seed 21–30

После результатов E25 масштаб 0,75 заранее зафиксирован как основной кандидат;
сравнение только с 1,0 — основная парная гипотеза. Выполнены десять новых seed
21–30, шесть тех же доменов, K=10, 10 query на класс и все 10 support-примеров
на адаптацию Hyper-Sym. Одни и те же query и адаптированные веса оценены с
масштабами 0,75 и 1,0. Масштаб не подбирался по query. Значения для 0,5 и 0
сохранены только как вторичные описательные контроли; гипотеза 0,5 не была
основной в этом прогоне.

**Результат.** Средняя accuracy@1 при 0,75 составила 46,24%, при 1,0 —
46,03%. Парная разность +0,21 п.п. (95% CI +0,07…+0,35), то есть интервал
не включает ноль, но абсолютный прирост мал. По фолдам разность составила:
Aircraft 0,00, Cars +0,40, CUB +0,50, Dogs +0,22, Flowers +0,40 и NABirds
−0,24 п.п. Четыре фолда дали прирост, один совпал, один ухудшился.
Дополнительный масштаб 0,5 дал +0,13 п.п. (95% CI −0,07…+0,33), что не
подтверждает его преимущество на этих seed.

**Вывод.** На новых seed 0,75 воспроизвёл небольшой, но положительный средний
эффект; результат поддерживает его как осторожную настройку, а не как крупное
улучшение. Интервал рассчитан по десяти seed после усреднения шести фиксированных
доменов. Проверка относится к той же исследовательской задаче и не заменяет
валидацию на новых доменах. Масштаб 1 можно оставить базовым для основных
сравнений, а 0,75 показывать отдельной ablation.

Артефакты: [60 строк по фолдам и seed](results/hypersym_scale075_confirm_k10_seeds21_30.csv),
[manifest разбиений и checkpoint-ов](results/hypersym_scale075_confirm_k10_seeds21_30.csv.manifest.json),
[сводка с CI](results/hypersym_scale075_confirm_k10_seeds21_30_summary.json).
Команда запуска: `..\\..\\.venv\\Scripts\\python.exe scripts/run_hypersym_fixed_scale_seeds.py --data-root ..\\..\\data --seeds 21,22,23,24,25,26,27,28,29,30 --output results/hypersym_scale075_confirm_k10_seeds21_30.csv`. Основной контраст 0,75 против 1 был зафиксирован до анализа новых query.

### E27. Агрегация top-3 оценок support для Hyper-Sym

Сравнили стандартный class score — среднее симметричных парных оценок query
со всеми десятью support-примерами — со средним трёх наибольших оценок (`top-3`).
В каждом эпизоде Hyper-Sym адаптировался один раз на всех 10 support, затем
обе агрегации использовали те же query, support, веса и `alpha` (масштаб 1).
Проведены шесть фолдов и десять новых seed 31–40. Top-3 вариант выбирает
support-примеры только по парным score query и не использует query labels.
Основная метрика — accuracy@1; pair accuracy сохранена как дополнительная.

**Результат.** Средняя accuracy@1 у mean-агрегации — 45,62%, у top-3 — 44,95%;
парная разность top-3 − mean составляет −0,67 п.п. (95% CI −1,30…−0,04).
Pair accuracy: 84,27% против 83,65%, разность −0,62 п.п. (95% CI
−0,77…−0,48). По accuracy@1 Flowers — единственный фолд с приростом (+0,90
п.п.); Aircraft −1,20, Cars −0,16, CUB −1,00, Dogs −1,38, NABirds −1,18
п.п. Top-3 ухудшил обе метрики в среднем, поэтому среднее по всем support
остаётся стандартной агрегацией.

**Вывод.** На проверенных scale и aggregation небольших постобработочных
изменений недостаточно для заметного улучшения Hyper-Sym. Следующая гипотеза —
слабая классификационная auxiliary loss — проверена отдельно в E28.

Артефакты: [60 строк по фолдам/seed](results/hypersym_support_aggregation_k10_seeds31_40.csv),
[сводка с парными интервалами](results/hypersym_support_aggregation_k10_seeds31_40_summary.json),
[manifest разбиений и checkpoints](results/hypersym_support_aggregation_k10_seeds31_40.csv.manifest.json),
[runner](scripts/run_hypersym_support_aggregation.py) и
[суммаризатор](scripts/summarize_hypersym_support_aggregation.py).

### E28. Слабая episodic CE-добавка к адаптации Hyper-Sym

Проверен заранее фиксированный вес `0.1` для episodic classification loss,
после того как E21 показал ухудшение при весе `1`. Контроль — обычный
`hyper-sym-classification` без CE. Использованы шесть LOOCV-фолдов, новые seed
41–50, K=10, 50 классов, 10 query на класс, layer4, 2 ядра, 16 выходных
каналов, alpha init 0.1, 10 эпох и 1 410 обновлений на вариант. В CE-варианте
на каждом обновлении support-классификационный градиент умножался на 0.1;
классификационные примеры выбирались из support, не query. Перед каждым
методом runner восстанавливает RNG из seed. Для каждой пары domain/seed совпали
checkpoint hash; CSV содержит 120 строк.

**Результат.** По 10 seed после усреднения шести доменов accuracy@1 изменилась
с 45,56% до 45,78%: парная разность `+0,22` п.п. (95% CI `−0,27…+0,70`).
Pair accuracy изменилась с 86,26% до 86,51%: разность `+0,25` п.п. (95% CI
`−0,02…+0,52`). Оба интервала включают ноль. По доменам top-1-разности CE
минус контроль составили: CUB `+0,88`, Cars `−0,26`, Dogs `+0,36`, Flowers
`+0,12`, NABirds `+0,10`, Aircraft `+0,10` п.п.; доменные интервалы также
не подтверждают устойчивый эффект. Среднее время адаптации выросло с 17,85 до
44,47 с на эпизод (около `2,49×`); число обновлений не изменилось.

**Вывод.** Вес `0.1` не показал надёжного улучшения ни accuracy@1, ни pair
accuracy, при этом адаптация стала примерно в 2,5 раза дольше. Не включать эту
добавку в основной Hyper-Sym. Вместе с отрицательным результатом для веса 1
(E21) это не даёт основания продолжать подбирать вес на target query. Следующий
разумный шаг — прекратить локальные настройки этой головы и перейти к
сопоставлению методов на фиксированном общем протоколе.

Артефакты: [120 строк по фолдам/seed](results/hypersym_ce_weight01_k10_seeds41_50.csv),
[парная сводка и CI](results/hypersym_ce_weight01_k10_seeds41_50_summary.json),
[сводка методов по доменам](results/hypersym_ce_weight01_k10_seeds41_50_summary.csv),
[manifest разбиений и checkpoint-ов](results/hypersym_ce_weight01_k10_seeds41_50.csv.manifest.json),
[runner](scripts/run_resnet18_comparison.py) и
[суммаризатор парной разницы](scripts/summarize_hypersym_episodic_ce.py).

### E29. Общая классификационная оценка адаптеров на LOOCV, K=10, классы ≥25

**Вопрос.** Сохраняются ли выводы о Hyper-Sym и RelationGCN, когда основная
метрика — стандартная accuracy@1 и в сравнении участвуют методы с общей
замороженной ResNet-18?

**Протокол.** Шесть LOOCV-фолдов, пять seed, 50 классов в каждом фолде,
10 support и 10 query на класс, K=10. Класс включался только при наличии не
менее 25 изображений. Все методы одного фолда используют один source-trained
ResNet-18 checkpoint; encoder и running statistics заморожены. Для каждого
фолда и seed все методы получили один и тот же support/query manifest.
Классификаторы по pooled final GAP использовали конечный выход ResNet-18;
Hyper-Sym использовал layer4, обе RelationGCN — layer3, TSA — многослойные
адаптеры ResNet, VPG-ResNet-L3 — порт локальных patch-evidence на layer3.
Таким образом, backbone и выборки общие, но точка и форма адаптации следуют
архитектурам методов и не являются одинаковым tap-слоем.

Основная метрика — top-1 классификация query по классам support. Дополнительная
`pair_accuracy` для всех десяти методов вычислена одинаково: cosine между
векторами оценок классов query. Для Hyper-Sym отдельно сохранена исходная прямая
парная метрика в `direct_pair_accuracy`; её среднее 86,40% не смешивается с
межметодной таблицей `pair_accuracy`. ДИ — 95% t-интервалы по пяти seed после
усреднения шести фиксированных фолдов; это вариация seed при фиксированном
наборе доменов, а не интервал по генеральной совокупности доменов.

При повторном использовании прежнего split manifest запуск остановился на
Cars: в старом списке был класс 37 с 24 изображениями. Поэтому этот manifest
невалиден для протокола ≥25; прогон перезапущен на свежих допустимых классах и
детерминированных support/query. Результаты E29 не являются парным сравнением
с прежними LOOCV CSV, а прежние значения pair accuracy из них нельзя напрямую
вычитать из новых стандартизованных class-score pair accuracy.

Linear и Cosine в E29 обучают отдельную голову по 500 размеченным support
изображениям на нормированных 512-мерных final-GAP признаках. Они используют
30 шагов Adam с learning rate 0,01. Метки query поступают в расчёт метрик.
В более близком E8 при K=10 их pair accuracy по профилям классов уже была
81,15% и 82,61% соответственно. В E29 она составляет 82,30% и 83,93%.
Кроме разбиений, линейная голова E29 включает bias, а прежняя линейная голова
E8 его не использовала. Данные двух прогонов не изолируют эффект этого изменения.

**Accuracy@1:**

| Метод | Среднее | 95% CI |
|---|---:|---:|
| Baseline ResNet-18 | 31,02% | 30,26–31,78% |
| ProtoNet ResNet-18 | 47,25% | 47,00–47,50% |
| Linear ResNet-18 | 47,59% | 46,83–48,35% |
| Cosine classifier ResNet-18 | 50,69% | 50,03–51,34% |
| RelationNet ResNet-18 | 45,57% | 44,91–46,23% |
| RelationGCN depthwise | 39,00% | 37,72–40,28% |
| RelationGCN dense | 43,49% | 42,64–44,35% |
| Hyper-Sym | 44,11% | 42,68–45,53% |
| VPG ResNet-L3 (порт) | 32,23% | 30,78–33,68% |
| **TSA ResNet-18** | **62,13%** | **61,51–62,75%** |

**Pair accuracy (cosine классовых оценок):**

| Метод | Среднее | 95% CI |
|---|---:|---:|
| Baseline ResNet-18 | 70,70% | 70,18–71,21% |
| ProtoNet ResNet-18 | 79,66% | 79,03–80,28% |
| Linear ResNet-18 | 82,30% | 81,96–82,64% |
| Cosine classifier ResNet-18 | 83,93% | 83,45–84,41% |
| RelationNet ResNet-18 | 76,97% | 76,07–77,88% |
| RelationGCN depthwise | 81,19% | 80,15–82,23% |
| RelationGCN dense | 85,30% | 84,90–85,71% |
| Hyper-Sym | 83,55% | 82,73–84,36% |
| VPG ResNet-L3 (порт) | 64,50% | 63,63–65,37% |
| **TSA ResNet-18** | **89,62%** | **88,82–90,41%** |

Парные разности, усреднённые по шести доменам внутри каждого seed: TSA выше
Hyper-Sym на 18,03 п.п. по accuracy@1 (95% CI 16,55…19,50) и на 6,07 п.п.
по pair accuracy (4,87…7,27). Dense RelationGCN выше depthwise версии на
4,49 п.п. top-1 (2,81…6,18) и 4,11 п.п. pair accuracy (3,41…4,81).
Разница top-1 между Hyper-Sym и dense RelationGCN мала и неопределённа:
Hyper-Sym +0,61 п.п. (−1,45…+2,67); по pair accuracy dense выше Hyper-Sym
на 1,76 п.п. (0,84…2,67).

Hyper-Sym в среднем занимает 43,67 с на эпизод, включая 8,64 с адаптации и
34,90 с оценки. Оценка включает 250 000 сравнений query с support в обоих
направлениях и отдельный замер прямой pair accuracy на 500 парах query.
У TSA полный метод занимает 10,86 с, из них 10,47 с адаптации и 0,265 с на
вычисление прототипов и предсказаний. Это время двух способов оценки эпизода.
Для задержки на одну пару нужен отдельный замер с одинаковыми границами таймера.
В E8 при K=10 полный метод занимал 8,82 с у Hyper-Sym и 10,94 с у TSA.
Тогда Hyper-Sym оценивал только 500 сэмплированных пар query.
Поле `peak_mb` измеряется в десятичных MB. Оно показывает 1 295 MB у Hyper-Sym
и 1 430 MB у TSA, с оговоркой о вложенных сбросах счётчика в пути TSA.
Depthwise RelationGCN: 110,33 с и 1 302 MB; dense: 184,81 с и 4 144 MB при
153,39M обучаемых параметров. Нулевое train time у baseline, ProtoNet и VPG
ожидаемо: эти ветви не оптимизируют параметры на support. Для методов с
адаптацией время положительное; исправленный профилировщик сохраняет CUDA
синхронизацию и отдельно измеряет adaptation/inference.

**Вывод.** В этом корректном общем backbone-сравнении TSA — явный лидер по
обеим метрикам. Hyper-Sym не провалился относительно depthwise RelationGCN,
но уступил TSA и top-1 косинусному классификатору. Dense RelationGCN статистически
неотличима от Hyper-Sym по top-1 на этих пяти seed, при этом имеет преимущество
в pair accuracy и существенно выше вычислительную цену. VPG-порт слаб; его
результат не является оценкой оригинальной ViT-архитектуры VPG.

Артефакты: [300 строк](results/loocv_resnet18_k10_classification_25plus.csv),
[сводка по доменам и общие CI](results/loocv_resnet18_k10_classification_25plus_summary.csv),
[run config](results/loocv_resnet18_k10_classification_25plus.csv.run.json),
[split/checkpoint manifest](results/loocv_resnet18_k10_classification_25plus.csv.manifest.json),
[runner](scripts/run_resnet18_comparison.py) и
[суммаризатор](scripts/analysis/summarize_resnet18_comparison.py).

Команда воспроизведения из worktree (все Python-запуски через проектный venv):

```powershell
..\..\.venv\Scripts\python.exe scripts\run_resnet18_comparison.py `
  --data-root ..\..\data `
  --datasets cub,cars,dogs,flowers,nabirds,aircraft `
  --seeds 1,2,3,4,5 --K-list 10 --M-per-class 10 `
  --eval-classes 50 --min-target-images-per-class 25 `
  --feature-level l4 --n-kernels 2 --out-ch 16 `
  --adapt-epochs 5 --lr-side 3e-4 --classification-metrics `
  --methods baseline-rn18,protonet-rn18,linear-rn18,cosclf-rn18,relationnet-rn18,relationgcn,relationgcn-full,hyper-sym-classification,vpg-resnet-l3,tsa-resnet18 `
  --checkpoint-dir runs\loocv_resnet18_k5_k10 `
  --output results\loocv_resnet18_k10_classification_25plus.csv
```

### E30. Разные слои для генерации и применения ядер Hyper-Sym

В E7 слой свёртки был layer3, но MLP генератора уже получал GAP из
layer4. E8 использовал layer4 в обеих ролях. E15 добавлял отдельную
динамическую ветвь, поэтому не проверял замену входа основного генератора.

В E30 запущен перебор всех 16 пар слоёв ResNet-18. Условия первого прохода:
K=10, seed 1, шесть доменов, разбиения E29, пять эпох адаптации, прямая
pair accuracy. Cosine residual использует прежний эмбеддинг layer4.
CSV и manifest сохраняются для каждой пары слоёв.

На этапе с фиксированным слоем применения layer4 получены следующие
средние по шести доменам:

| Слой генератора | Прямая pair accuracy |
|---|---:|
| layer4 | 86,37% |
| layer3 | 81,01% |
| layer2 | 78,04% |
| layer1 | 77,15% |

Контроль [layer4 → layer4](results/hypersym_cross_layer_k10_seed1_hyper-sym_l4_to_l4.csv)
воспроизвёл прямую pair accuracy E29 для seed 1 во всех фолдах с теми же
checkpoint SHA-256. Данные при применении ядер к layer4 поддерживают
сохранение layer4 на входе генератора. Это предварительное наблюдение
по одному seed. Прогон остановлен после первых семи полных сочетаний,
чтобы перейти к проверке слоя применения с фиксированным входом генератора.

Скрипт и команда возобновления — [run_hypersym_cross_layer.ps1](scripts/run_hypersym_cross_layer.ps1).

### E31. Слой применения ядер и число эпох при фиксированном генераторе

Проверяются четыре слоя применения ядер и три бюджета адаптации:
5, 10 и 20 эпох. Генератор получает GAP из layer4 во всех конфигурациях.
Используются шесть LOOCV доменов и пять seed на одних и тех же разбиениях
E29 при K=10. Контроль — применение на layer4 при том же числе эпох.
Сохраняются accuracy@1, исходная прямая pair accuracy и диагностика по
профилям классов. Выбранная сетка позволяет проверить, зависит ли эффект
слоя применения от длительности обучения. Query оценивает каждую
фиксированную конфигурацию. Для выбора рабочей конфигурации и подтверждения
её качества нужна отдельная выборка.

Запуск из worktree. Повтор той же команды продолжает уже начатые CSV.

```powershell
& .\scripts\run_hypersym_cross_layer.ps1 -Seeds '1,2,3,4,5' -GeneratorLevels l4 -Levels l3,l4,l2,l1 -Epochs 5,10,20 -Classification
```

#### Промежуточный срез 1 декабря 2026 г.

Завершились восемь конфигураций на 5 и 10 эпохах. Во всех 240 строках
проверены уникальность пары домен/seed, совпадение support/query и хешей
checkpoint с E29. Средние по шести доменам и пяти seed приведены в процентах.

| Слой применения | Accuracy@1, 5 | Accuracy@1, 10 | Прямая pair accuracy, 5 | Прямая pair accuracy, 10 |
|---|---:|---:|---:|---:|
| layer1 | 35,19 | 35,64 | 77,76 | 78,02 |
| layer2 | 35,52 | 36,83 | 79,06 | 79,82 |
| layer3 | 38,89 | 42,09 | 82,34 | 83,36 |
| layer4 | 44,11 | 45,96 | 86,40 | 86,98 |

Переход с 5 на 10 эпох дал layer3 +3,20 п.п. по accuracy@1 (парный
95% ДИ +2,20…+4,20), layer4 — +1,85 п.п. (+0,70…+3,01).
При одинаковых 10 эпохах layer3 отстаёт от layer4 на 3,87 п.п.
(парный 95% ДИ отставания 2,51…5,24). Flowers — единственный домен с
более высокой средней accuracy@1 у layer3 (72,08% против 70,40%).
Интервалы рассчитаны по пяти парным разностям после усреднения шести
фиксированных доменов внутри seed.

На момент среза у layer3 при 20 эпохах завершён только CUB. Средняя
accuracy@1 на нём составляет 38,24% против 39,16% при 10 эпохах.
Остальные домены и слои для 20 эпох ещё считаются.

#### Итог проверки 20 эпох

E31 завершён, 360 строк. При 20 эпохах accuracy@1 по слоям применения
layer1–layer4 составила 33,73%, 35,87%, 42,15% и 46,00%.
Прямая pair accuracy составила 76,65%, 78,30%, 82,93% и 86,20%.
Парная разность 20 минус 10 эпох по accuracy@1 у layer3 равна +0,06 п.п.
(95% ДИ от −0,80 до +0,92), у layer4 +0,04 п.п. (от −0,82 до +0,90).
Продление до 20 эпох не показало заметного прироста классификации на этих
двух слоях, а прямая pair accuracy в среднем снизилась на всех четырёх.

### E32. Пространственное сжатие динамической головы на layer3

Запущены три варианта: динамическая свёртка со stride 2, динамическая
свёртка со stride 1 с дополнительной обучаемой свёрткой 3×3 со stride 2
после активации и повторный контроль без сжатия. Обучаемая свёртка
использует 16 входных и выходных каналов и имеет общие веса для двух ядер
и обоих направлений. Контроль повторяется для сопоставления времени.

Генератор получает GAP layer4. Слой применения layer3, K=10, 10 эпох,
пять seed и шесть доменов. Используются разбиения E29, совпадающие с E31.
Переход с 10 на 20 эпох в E31 не дал заметного выигрыша для layer3,
поэтому для всех вариантов E32 выбран бюджет 10 эпох. Сравнение качества
по accuracy@1 и прямой pair accuracy проводится внутри E32 и с
контролем layer4 на 10 эпохах из E31.

Команда запуска и возобновления из worktree:

```powershell
& .\scripts\run_hypersym_spatial_downsample.ps1
```

Файлы по вариантам: [stride 2](results/hypersym_spatial_downsample_k10_l3_stride2.csv),
[обучаемая свёртка](results/hypersym_spatial_downsample_k10_l3_learned.csv),
[контроль](results/hypersym_spatial_downsample_k10_l3_none.csv).

E32 завершён. В каждом из трёх CSV есть 30 уникальных пар домен/seed,
для каждого CSV записана сводка.

| Вариант | Accuracy@1 | Прямая pair accuracy | Оценка, с | Весь эпизод, с |
|---|---:|---:|---:|---:|
| Контроль layer4 → layer3 | 42,09% | 83,36% | 42,04 | 59,00 |
| Динамическая свёртка stride 2 | 42,30% | 83,51% | 26,09 | 39,58 |
| Дополнительная обучаемая свёртка | 42,43% | 83,18% | 41,53 | 59,03 |

Парная разность accuracy@1 со своим контролем для stride 2 равна +0,21 п.п.
(95% ДИ от +0,01 до +0,42), для дополнительной свёртки +0,35 п.п.
(от −0,10 до +0,79). Оценка со stride 2 заняла на 38% меньше времени.

### E33. Остаточное уточнение динамической головы на layer3

Запущен [прогон E33](scripts/run_hypersym_spatial_refinement.ps1)
на 5, 10 и 15 эпохах. Шесть вариантов головы, пять seed и шесть доменов
при K=10 дают 540 строк. Команда запуска и возобновления из worktree:

```powershell
& .\scripts\run_hypersym_spatial_refinement.ps1
```

#### Промежуточный срез 1 декабря 2026 г.

На 5 эпохах завершились пять режимов из шести. Их 150 эпизодов совпали
с E29 по support/query и SHA-256 исходных весов. MaxPool ещё считается.

| Вариант | Accuracy@1 | Прямая pair accuracy | Оценка, с | BCE последней эпохи |
|---|---:|---:|---:|---:|
| stride2 | 39,49% | 82,47% | 27,39 | 0,4193 |
| plain-block | 36,33% | 81,29% | 29,96 | 0,3756 |
| residual-block | 37,76% | 82,66% | 30,15 | 0,3430 |
| depthwise-residual | 39,08% | 82,87% | 38,15 | 0,3629 |
| dynamic-residual | 39,41% | 83,00% | 37,61 | 0,3459 |

Остаточная связь подняла accuracy@1 относительно того же блока без skip
на 1,43 п.п. (парный 95% ДИ от +0,47 до +2,39). Динамический блок и
stride 2 различаются на −0,09 п.п. по accuracy@1 (от −0,69 до +0,52).
Бюджеты 10 и 15 эпох нужны, чтобы сравнить изменение support BCE и
качества на query для каждой архитектуры.

#### Итог E33

Завершены все 18 конфигураций, 540 строк. В каждом CSV по 30 уникальных
пар домен/seed. Проверены совпадение support/query и SHA-256 исходных весов
с E29 и наличие сводки по каждой конфигурации.

| Вариант | Accuracy@1, 5/10/15 эпох | Прямая pair accuracy, 5/10/15 эпох |
|---|---|---|
| stride2 | 39,49 / 42,30 / 42,36% | 82,47 / 83,51 / 83,12% |
| plain-block | 36,33 / 38,57 / 39,15% | 81,29 / 82,08 / 82,54% |
| residual-block | 37,76 / 39,56 / 40,61% | 82,66 / 83,34 / 83,33% |
| depthwise-residual | 39,08 / 40,53 / 41,25% | 82,87 / 83,20 / 83,32% |
| dynamic-residual | 39,41 / 40,38 / 40,95% | 83,00 / 82,77 / 83,16% |
| maxpool | 38,19 / 40,95 / 42,17% | 81,76 / 82,70 / 82,55% |

У stride2 переход с 10 на 15 эпох дал +0,06 п.п. accuracy@1
(парный 95% ДИ от −0,74 до +0,86) и −0,39 п.п. прямой pair accuracy
(от −1,15 до +0,37). BCE на support снизилась с 0,2745 до 0,1652.
Средняя accuracy@1 выросла у всех вариантов, поэтому явного падения
основной метрики к 15 эпохам не обнаружено. Прибавка в accuracy@1
подтверждается интервалом у обычного блока со skip (+1,05 п.п.,
от +0,37 до +1,73). Интервалы рассчитаны по пяти seed после усреднения
разностей по шести фиксированным доменам внутри seed.

Для классификации на layer3 предпочтителен stride2 с 10 эпохами:
42,30% accuracy@1 и 83,51% прямой pair accuracy при 27,18 с оценки,
40,16 с полного эпизода и 909 MB пика по счётчику CUDA. Это меньше
времени оценки, чем у любого другого варианта при тех же 10 эпохах.
До исходного layer4 на 10 эпохах остаётся 3,66 п.п. accuracy@1
(парный 95% ДИ отставания от 2,21 до 5,11).

### E34. Адаптация Hyper-Sym до 30 эпох

Сравниваются обычный layer4 → layer4 и layer4 → layer3 с динамической
свёрткой stride 2. Для каждого эпизода модель обучается один раз до
30 эпох. Оценка на 20, 25 и 30 эпохах происходит на одной траектории
с теми же весами и состоянием AdamW. Замороженные source checkpoint
загружаются из кэша. В E31 и E33 сохранялись метрики эпизодов, поэтому
готовых состояний target адаптеров оттуда для продолжения нет.

K=10, 50 классов, 10 query на класс, пять seed и шесть доменов на
разбиениях E29. Сохраняются accuracy@1, прямая pair accuracy, BCE за
последнюю эпоху, число шагов и время на каждой точке. В сводке будут
средние и интервалы по отдельным доменам. Ожидается 180 строк.
Возобновление пропускает завершённые эпизоды. Незавершённый эпизод
повторяется с начала его траектории.

Запущен из worktree:

```powershell
& .\scripts\run_hypersym_long_adaptation.ps1
```

Файлы: [layer4](results/hypersym_long_adaptation_k10_l4_to_l4.csv),
[layer3 stride 2](results/hypersym_long_adaptation_k10_l4_to_l3.csv).

**Итог.** Сохранены 180 строк, по 30 уникальных эпизодов на каждую
комбинацию слоя и эпохи. Разбиения и SHA-256 исходных весов совпали с E29.
На 20 эпохах layer4 точно воспроизвёл accuracy@1 и прямую pair accuracy
E31 во всех 30 эпизодах. Ниже в ячейках указаны accuracy@1 / прямая pair
accuracy, обе в процентах. Доменная разбивка с ДИ есть в сводках
[layer4](results/hypersym_long_adaptation_k10_l4_to_l4_summary.csv)
и [layer3 stride 2](results/hypersym_long_adaptation_k10_l4_to_l3_summary.csv).

| Фолд | layer4 · 20 | layer4 · 25 | layer4 · 30 | layer3 · 20 | layer3 · 25 | layer3 · 30 |
|---|---:|---:|---:|---:|---:|---:|
| Aircraft | 29,20 / 80,43 | 30,04 / 81,01 | 30,28 / 80,60 | 26,28 / 79,39 | 27,72 / 79,71 | 28,12 / 79,01 |
| Cars | 30,08 / 80,68 | 31,04 / 80,49 | 31,12 / 80,36 | 28,04 / 77,34 | 29,20 / 77,59 | 28,32 / 76,82 |
| CUB | 47,48 / 87,49 | 46,64 / 87,55 | 45,76 / 86,93 | 39,28 / 81,29 | 39,96 / 80,75 | 39,32 / 81,17 |
| Dogs | 57,20 / 92,74 | 57,64 / 92,44 | 56,52 / 92,42 | 52,40 / 88,58 | 51,48 / 88,01 | 51,60 / 88,16 |
| Flowers | 70,40 / 92,65 | 70,12 / 92,58 | 69,12 / 92,36 | 73,32 / 92,99 | 73,16 / 92,79 | 73,84 / 92,12 |
| NABirds | 41,64 / 83,22 | 40,84 / 83,46 | 40,84 / 83,40 | 35,12 / 77,86 | 35,40 / 78,03 | 36,24 / 77,56 |
| Среднее | 46,00 / 86,20 | 46,05 / 86,26 | 45,61 / 86,01 | 42,41 / 82,91 | 42,82 / 82,81 | 42,91 / 82,47 |

У layer4 переход от прежних 10 эпох к 25 дал +0,09 п.п. accuracy@1
(парный 95% ДИ от −1,26 до +1,45) и −0,72 п.п. прямой pair accuracy
(от −1,21 до −0,24). У layer3 stride 2 переход от 10 к 30 эпохам дал
+0,61 п.п. accuracy@1 (от +0,29 до +0,92) и −1,04 п.п. прямой pair
accuracy (от −2,04 до −0,04). Эти интервалы описывают пять seed на шести
фиксированных доменах без поправки на множественные сравнения.

BCE на support снизилась с 0,0447 до 0,0305 у layer4 и с 0,0966 до
0,0468 у layer3 между 20 и 30 эпохами. У layer4 прирост классификации
относительно 10 эпох не подтверждён, тогда как прямая оценка пар ниже.
У layer3 небольшой выигрыш accuracy@1 на 30 эпохах сопровождается
ухудшением прямой оценки пар. Для общего режима остаются разумными
10 эпох на layer4. Слой layer3 даёт преимущество по accuracy@1 на Flowers
при каждом из проверенных в E34 бюджетов.

## Сводка предварительного этапа

Для внешней проверки выбран Hyper-Sym layer4 → layer4 с 10 эпохами.
В [сводном отчёте](results/preliminary_loocv_summary.md) есть 95% ДИ
по сравнениям E29 и абляциям E31–E34, а также парные разности с TSA,
косинусным классификатором и dense RelationGCN по фолдам.
По общей парной метрике через профили классов Hyper-Sym занимает третье
место из десяти. Его прямая pair accuracy вынесена отдельно.

На Meta Omnium проведена проверка запуска на четырёх эпизодах
PLT_VIL_Mini с локальным source checkpoint. Полная внешняя оценка
подготовлена в [скрипте](scripts/run_meta_omnium_final.ps1).

### E35. Meta Omnium с выбранным Hyper-Sym

Завершены 24 000 эпизодов (четыре OOD-домена, два режима, 600 эпизодов
и пять source seed), 280 уникальных агрегированных строк для семи методов.
Проверены полнота манифеста и отсутствие пересечения support/query.
Локальный протокол использует 5-way, 5 query на класс и режимы variable
K=1–5 и fixed K=5. Hyper-Sym использует layer4 → layer4 и 10 эпох.

Средние accuracy@1 по четырём доменам с 95% ДИ по source seed:

| Метод | Variable-shot | 5-shot |
|---|---:|---:|
| TSA | 82,36 [82,09; 82,62] | 88,88 [88,63; 89,13] |
| VPG ResNet-L3 | 82,00 [81,71; 82,28] | 87,38 [87,11; 87,65] |
| ProtoNet | 80,18 [79,49; 80,88] | 85,51 [84,77; 86,24] |
| Linear | 80,20 [79,66; 80,73] | 85,21 [84,61; 85,81] |
| Cosine classifier | 78,31 [77,79; 78,83] | 83,55 [82,83; 84,27] |
| Hyper-Sym | 73,52 [72,43; 74,61] | 81,82 [81,19; 82,45] |
| Siamese baseline | 71,33 [70,50; 72,15] | 75,20 [74,25; 76,16] |

Hyper-Sym занимает шестое место по accuracy@1 и общей парной метрике
по профилям классов при обоих режимах. Парные разности accuracy@1 с
baseline +2,19 п.п. [1,83; 2,56] и +6,62 п.п. [6,14; 7,10], с TSA
−8,84 п.п. [−9,95; −7,73] и −7,06 п.п. [−7,76; −6,36].
Прямая pair accuracy Hyper-Sym соответственно 83,01% [82,37; 83,65]
и 86,72% [86,34; 87,09]. Общая оценка по профилям классов у Hyper-Sym
81,69% [80,84; 82,54] и 85,35% [84,71; 85,99], у TSA
90,53% [90,37; 90,69] и 93,99% [93,84; 94,13].
Сравнение двух режимов мотивирует абляцию с большим support. Эффект
отдельного K внутри variable из сохранённых средних восстановить нельзя.

Артефакты: [исходный CSV](results/meta_omnium_final.csv) и
[сводка по доменам и режимам](results/meta_omnium_final_summary.csv).

### E36. Размер support на Meta-Album Micro

Завершены 2 700 эпизодов для Danish Fungi и Textures-ALOT, K=5, 10 и 20,
трёх source seed и пяти методов. Для каждого домена и K проверены 150
эпизодов на seed. По манифесту классы и query совпадают между K, support
вложены, пересечений support/query нет. Hyper-Sym использует layer4 → layer4
и 10 эпох. С ростом K растёт число пар и шагов внутри этого бюджета эпох.

Средняя accuracy@1 по двум доменам в процентах с 95% t-интервалом по трём
source seed после усреднения доменов внутри каждого seed.

| Метод | K=5 | K=10 | K=20 |
|---|---:|---:|---:|
| TSA | 76,20 [75,65–76,75] | 80,56 [80,18–80,94] | 84,25 [83,29–85,22] |
| VPG ResNet-L3 | 71,32 [70,79–71,84] | 74,25 [73,21–75,29] | 76,41 [75,24–77,57] |
| ProtoNet | 74,78 [73,97–75,59] | 78,18 [77,78–78,58] | 80,29 [79,29–81,29] |
| Hyper-Sym | 73,59 [72,73–74,44] | 79,36 [78,38–80,33] | 82,84 [81,35–84,33] |
| Siamese baseline | 70,59 [68,84–72,33] | 73,19 [70,65–75,73] | 74,67 [72,46–76,88] |

| Домен | Hyper-Sym, K=5 / 10 / 20 | TSA, K=5 / 10 / 20 | Изменение разности Hyper-Sym − TSA от K=5 к K=20, п.п. |
|---|---|---|---:|
| Danish Fungi | 48,73 / 59,11 / 65,75 | 52,86 / 61,34 / 68,64 | +1,24 [−3,26; +5,74] |
| Textures-ALOT | 98,44 / 99,60 / 99,93 | 99,54 / 99,78 / 99,87 | +1,16 [+0,24; +2,07] |
| Среднее | 73,59 / 79,36 / 82,84 | 76,20 / 80,56 / 84,25 | +1,20 [−1,50; +3,90] |

Hyper-Sym прибавил 9,25 п.п. accuracy@1 от K=5 к K=20
[7,13; 11,38] и занял второе место в среднем при K=10 и K=20.
На Danish Fungi TSA также прибавил 15,78 п.п., а на Textures-ALOT
несколько методов упираются в потолок. Интервалы разностей рассчитаны
попарно по source seed. Два фиксированных домена и три seed ограничивают
переносимость оценок. Разность в пользу Hyper-Sym относительно ProtoNet
при K=20 составляет +2,55 п.п. [1,88; 3,22].

По общей парной метрике Hyper-Sym получил 80,32 / 85,66 / 88,27%,
TSA — 84,37 / 86,90 / 89,49%. От K=5 к K=20 отставание сократилось
на 2,83 п.п. [0,90; 4,76]. Прямая pair accuracy Hyper-Sym составила
81,73 / 85,36 / 88,14%.

Среднее время Hyper-Sym на эпизод составило 1,23 / 2,16 / 7,95 с,
TSA — 0,69 / 1,18 / 2,33 с. Время включает адаптацию и расчёт метрик,
в том числе дополнительную прямую парную оценку Hyper-Sym.

[Исходный CSV](results/meta_album_micro_support.csv) ·
[Сводка с 95% ДИ по доменам](results/meta_album_micro_support_summary.csv) ·
[Манифест эпизодов](results/meta_album_micro_support.csv.episodes.json).

### E37. Hyper-Sym до K=30 на шести доменах Meta-Album Micro

К двум доменам E36 добавлены WHOI Plankton, Stanford Dogs, RSI-CB и
Stanford 40 Actions. Протокол сохраняет пять query на класс и одни и те
же query и классы для вложенных support при K=10, 20 и 30. В полном
прогоне 50 эпизодов на домен и K, три source seed и три метода
(Hyper-Sym, TSA, ProtoNet). Основное сравнение — парное изменение
разрыва accuracy@1 между Hyper-Sym и TSA при росте K.

Динамические ядра применяются блоками по 32 ко всем кандидатам.
Два направления, симметризация, косинусная составляющая и усреднение
по классу сохраняются. На RTX 4070 SUPER после адаптации оценка
25 query заняла 151 → 3,4 мс при K=10, 313 → 4,7 мс при K=20
и 446 → 6,5 мс при K=30. Это замер на одном эпизоде Danish Fungi
на каждый K с уже извлечёнными признаками. Предсказания совпали для
всех 75 query. Максимальная абсолютная разность логитов в FP32
составила 7,2×10⁻⁷. Адаптация отдельно заняла 2,3 / 7,5 / 9,5 с.

Пилот завершил 18 эпизодов. Проверены вложенность support и совпадение
query на всех шести доменах. Экстраполяция замеров трёх методов на полный
объём даёт 49 мин при K=10, 151 мин при K=20 и 203 мин при K=30.
Полный прогон запущен, с накладными расходами ожидается около семи часов.

[Скрипт запуска](scripts/run_meta_album_micro.ps1) ·
[пилот](results/meta_album_micro_six_domains_pilot.csv) ·
[исходный CSV полного прогона](results/meta_album_micro_six_domains.csv).

**Промежуточный срез 4 декабря 2026 г.** Прогон прервался после
1 340 из 2 700 сохранённых эпизодов. Полностью завершены 26 из 54
блоков, ещё 40 эпизодов сохранены для Plankton при K=30 и seed=2.
Причина остановки в журнале не указана.

Средняя accuracy@1 по шести доменам на полностью завершённом seed=1.

| Метод | K=10 | K=20 | K=30 |
|---|---:|---:|---:|
| TSA | 85,69% | 89,08% | 90,71% |
| Hyper-Sym | 82,33% | 87,36% | 88,44% |
| ProtoNet | 80,95% | 83,69% | 84,40% |

Hyper-Sym приблизился к TSA с 3,36 п.п. при K=10 до 1,72 п.п.
при K=20. При K=30 разрыв составил 2,27 п.п. На четырёх новых
доменах разрыв составил 3,88 / 1,90 / 2,02 п.п. соответственно.
Этот срез использует один source seed для всех доменов и K.

**Итог E37.** Завершены 2 700 эпизодов и 162 строки по методам. Проверены
совпадение классов и query между K, вложенность support и отсутствие
пересечений support/query. Ниже средние по шести доменам с 95% t-ДИ
по трём source seed. Разрыв считается попарно как TSA − Hyper-Sym.

| Accuracy@1 | K=10 | K=20 | K=30 |
|---|---:|---:|---:|
| TSA | 85,56 [85,24–85,88] | 89,28 [88,52–90,03] | 90,88 [90,05–91,71] |
| Hyper-Sym | 82,96 [81,49–84,43] | 87,45 [86,53–88,36] | 88,90 [87,54–90,26] |
| ProtoNet | 81,99 [79,75–84,23] | 84,48 [82,78–86,19] | 84,98 [83,73–86,24] |
| Разрыв, п.п. | 2,60 [0,82–4,38] | 1,83 [0,29–3,37] | 1,98 [0,19–3,76] |

Hyper-Sym прибавил 4,49 п.п. [3,29–5,69] от K=10 к K=20 и 1,45 п.п.
[0,65–2,26] от K=20 к K=30. Сокращение разрыва с TSA составило
0,77 п.п. [−1,26…2,81] и −0,15 п.п. [−1,02…0,71] соответственно.
На четырёх новых доменах разрыв составил 3,23 / 1,97 / 1,96 п.п.
Интервалы изменения разрыва на этих доменах также включают ноль.

| Домен | TSA − Hyper-Sym при K=10, п.п. | K=20 | K=30 |
|---|---:|---:|---:|
| Stanford 40 Actions | 5,63 | 4,93 | 4,59 |
| Stanford Dogs | 2,05 | 0,35 | 0,21 |
| Danish Fungi | 2,35 | 3,01 | 4,00 |
| WHOI Plankton | 3,09 | 1,47 | 2,13 |
| RSI-CB | 2,13 | 1,15 | 0,91 |
| Textures-ALOT | 0,35 | 0,05 | 0,03 |

По общей pair accuracy разрыв при K=10/20/30 составил
2,27 / 1,24 / 1,67 п.п. При переходе от K=10 к K=20 он сократился
на 1,03 п.п. [0,23–1,83]. Среднее полное время эпизода Hyper-Sym
составило 1,96 / 7,72 / 10,13 с, TSA — 1,16 / 2,32 / 3,32 с.

Разрыв общей pair accuracy в п.п., парный 95% ДИ по source seed.

| Домен | K=10 | K=20 | K=30 |
|---|---:|---:|---:|
| Stanford 40 Actions | 3,97 [0,03…7,91] | 3,75 [1,83…5,68] | 4,03 [1,73…6,32] |
| Stanford Dogs | 2,28 [0,03…4,53] | 0,50 [−0,63…1,64] | 0,73 [0,17…1,30] |
| Danish Fungi | 2,46 [−0,86…5,79] | 2,15 [−0,91…5,20] | 3,41 [0,19…6,64] |
| WHOI Plankton | 3,32 [0,44…6,20] | 0,75 [−0,31…1,82] | 1,48 [0,22…2,73] |
| RSI-CB | 1,38 [0,51…2,24] | 0,31 [−0,30…0,91] | 0,36 [0,22…0,50] |
| Textures-ALOT | 0,23 [−0,05…0,50] | 0,00 [−0,01…0,01] | 0,00 [−0,02…0,03] |

Общая pair accuracy сравнивает косинусное сходство профилей оценок
классов. Отбираются по пять пар каждого типа на класс, все методы
получают один и тот же набор пар. Отдельная прямая pair accuracy
Hyper-Sym использует score его сиамской головы и составила
88,95 / 92,47 / 93,37% при K=10/20/30.

[Сводка с 95% ДИ по доменам](results/meta_album_micro_six_domains_summary.csv).

### E38. VPG на layer3 и layer4 замороженного ResNet-18

Подготовлено парное сравнение `vpg-resnet-l3` и `vpg-resnet-l4`.
В обоих вариантах локальные признаки берутся из ячеек выбранной карты,
глобальные — через усреднение той же карты. Смешивание локальной и
глобальной оценок сохраняет прежние коэффициенты. Метрики — accuracy@1,
общая pair accuracy и время эпизода. Разность L4 − L3 следует считать
попарно по одним seed и эпизодам и приводить 95% ДИ по seed.

| Протокол | Условия | CSV |
|---|---|---|
| LOOCV E29 | Шесть фолдов, K=10, 50 классов, 10 query на класс, пять seed | `results/loocv_vpg_layers.csv` |
| Meta Omnium E35 | Четыре домена, variable K=1–5 и fixed K=5, 600 эпизодов на домен и режим, пять seed | `results/meta_omnium_vpg_layers.csv` |
| Meta-Album Micro E37 | Шесть доменов, K=10/20/30, 50 эпизодов на домен и K, три seed | `results/meta_album_micro_six_domains_vpg_layers.csv` |
| Meta-Album Micro E36 | Два домена, K=5/10/20, 150 эпизодов на домен и K, три seed | `results/meta_album_micro_support_vpg_layers.csv` |

LOOCV использует точные разбиения E29 и сверяет SHA-256 весов. Для
внешних бенчмарков используются сохранённые манифесты и совместимые
существующие source checkpoint. E37 раньше не включал VPG, поэтому
на этом наборе L3 и L4 будут оценены впервые.

```powershell
& .\scripts\run_vpg_layer_comparison.ps1 -Benchmark LOOCV
& .\scripts\run_vpg_layer_comparison.ps1 -Benchmark MetaOmnium
& .\scripts\run_vpg_layer_comparison.ps1 -Benchmark MetaAlbumMicro
& .\scripts\run_vpg_layer_comparison.ps1 -Benchmark MetaAlbumMicro -TwoDomains
```

LOOCV и шестидоменный Meta-Album Micro завершены. Разности L4 − L3
рассчитаны по одним эпизодам и весам, 95% t-ДИ по source seed
после усреднения доменов внутри seed.

| Протокол | Accuracy@1 L3 | Accuracy@1 L4 | Разность accuracy@1, п.п. | Разность общей pair accuracy, п.п. |
|---|---:|---:|---:|---:|
| LOOCV K=10 | 32,23% | 50,00% | +17,77 [16,24…19,30] | +16,09 [15,05…17,12] |
| Meta-Album Micro K=10 | 75,97% | 83,32% | +7,35 [5,99…8,71] | +6,89 [4,88…8,91] |
| Meta-Album Micro K=20 | 79,41% | 85,98% | +6,57 [4,80…8,33] | +6,49 [4,91…8,07] |
| Meta-Album Micro K=30 | 80,67% | 86,82% | +6,15 [4,95…7,34] | +6,38 [4,58…8,18] |

LOOCV: L4 выше по accuracy@1 на пяти фолдах из шести. На Flowers
разность −2,76 п.п. Meta-Album Micro: L4 выше на четырёх доменах из
шести при всех K. RSI-CB и Textures-ALOT выигрывают от L3.
При K=20 время метода на эпизод сократилось с 50 до 17 мс.

Meta Omnium и двухдоменный Meta-Album Micro также завершены. На Meta
Omnium разность L4 − L3 по accuracy@1 составила −0,61 п.п. [−1,29…0,07]
в variable-shot и −0,53 п.п. [−1,21…0,15] при K=5. На двух доменах
Meta-Album прирост L4 составил +4,30 [3,52…5,08], +4,99 [3,34…6,63]
и +5,23 [4,39…6,06] п.п. при K=5/10/20.

VPG добавлен в отдельные объединённые таблицы с сохранением исходных CSV.
Совпадение эпизодов проверено по манифестам. Повторные значения VPG-L3
сверены с исходными там, где он уже присутствовал.

- [LOOCV E29](results/loocv_resnet18_k10_classification_25plus_with_vpg_layers.csv)
- [Meta Omnium E35](results/meta_omnium_final_with_vpg_layers.csv)
- [Meta-Album Micro E36](results/meta_album_micro_support_with_vpg_layers.csv)
- [Meta-Album Micro E37](results/meta_album_micro_six_domains_with_vpg_layers.csv)

### E39. Meta-Album Micro с десятью query и пятью source seed

Запущен повтор E37 на шести доменах, K=10/20/30, 50 эпизодах на домен
и K и пяти существующих source checkpoint. Всего 4 500 эпизодов.
Сравниваются Hyper-Sym, TSA, ProtoNet и оба варианта VPG. Манифест
сохраняет классы, прежний support и пять исходных query. К ним добавлены
пять изображений класса, отсутствующих в максимальном support и query.

Первичный контраст — изменение разрыва TSA − Hyper-Sym между K.
Интервалы будут рассчитаны по пяти source seed. Сравнение по размеру
query использует согласованные seed 1–3. Для общей парной метрики
сохранён прежний бюджет случайных пар на класс.

```powershell
& .\scripts\run_meta_album_micro.ps1 -SixDomains -TenQueries
```

**Итог.** Завершены 4 500 эпизодов, все 450 строк по методам. Проверены
совпадение классов, support и первых пяти query с E37, вложенность support
и отсутствие пересечения support/query. Siamese baseline в E39 не входил.

| K | Hyper-Sym accuracy@1 | Разрыв TSA − Hyper-Sym, accuracy@1, п.п. | Разрыв по общей pair accuracy, п.п. |
|---|---:|---:|---:|
| 10 | 82,72 [81,93…83,52] | 2,99 [2,05…3,93] | 2,58 [1,72…3,44] |
| 20 | 87,39 [86,96…87,82] | 2,04 [1,55…2,53] | 1,60 [1,13…2,07] |
| 30 | 88,83 [88,38…89,27] | 2,09 [1,61…2,58] | 2,07 [1,58…2,56] |

Парное сокращение разрыва от K=10 к K=20 составляет 0,95 п.п.
[0,21…1,69] по accuracy@1 и 0,98 п.п. [0,50…1,47] по общей pair
accuracy. От K=20 к K=30 парный прирост accuracy@1 Hyper-Sym равен
1,44 п.п. [1,10…1,78], а изменение разрыва с TSA по accuracy@1,
в направлении сокращения, равно −0,05 п.п. [−0,42…0,32]. По общей pair
accuracy разрыв вырос на 0,48 п.п. [0,26…0,69]. Hyper-Sym опережает
VPG-L4 по accuracy@1 при K=20 и K=30 на 1,72 [1,04…2,40] и 2,33
[1,75…2,91] п.п. соответственно. При K=10 VPG-L4 выше на 0,33 п.п.
[0,11…0,55]. Прямая pair accuracy Hyper-Sym составила
88,29 [87,62…88,97], 92,02 [91,56…92,49] и 92,83 [92,41…93,25]%.

На общих seed 1–3 изменение разрыва accuracy@1 при увеличении query
с пяти до десяти составляет −0,01 [−0,69…0,67], +0,09 [−0,66…0,84] и
−0,06 [−0,90…0,79] п.п. Все интервалы включают ноль.

[Исходные результаты E39](results/meta_album_micro_six_domains_q10.csv) ·
[Сводка с ДИ по доменам](results/meta_album_micro_six_domains_q10_with_baseline_summary.csv).

**Досчёт Siamese baseline.** Сохранены все 90 блоков на 4 500 эпизодах.
Манифест совпал с E39. При K=10/20/30 accuracy@1 составляет
72,22 [70,59…73,85] / 74,47 [72,63…76,30] / 75,06 [73,36…76,76]%.
Общая pair accuracy — 79,30 [77,62…80,99] / 80,01 [78,44…81,59] /
80,24 [78,64…81,84]%. Парное преимущество Hyper-Sym по accuracy@1
составило 10,50 [9,42…11,58] / 12,92 [11,18…14,67] /
13,76 [12,31…15,22] п.п. Интервалы рассчитаны по пяти source seed.
[CSV досчёта](results/meta_album_micro_six_domains_q10_baseline.csv) ·
[Объединённый CSV](results/meta_album_micro_six_domains_q10_with_baseline.csv).

### E40. Отдельный замер времени и CUDA-памяти

После E39 измерены 11 основных методов на одних и тех же 24 эпизодах
Danish Fungi и Textures-ALOT. Используются K=10/20/30, десять query на
класс и source seed 1. Hyper-Sym использует оптимизированный блок ядер.
Кэш признаков создаётся заново для каждого метода. Записываются время
адаптации, время оценки, полное время метода и пики allocated/reserved
CUDA в МиБ. Пики охватывают весь эпизод, включая веса и кэш.

[Скрипт замера](scripts/run_meta_album_runtime.ps1) ·
[Протокол](benchmark_protocols.md#dedicated-runtime-and-memory-measurement).
[Результаты E40](results/meta_album_micro_runtime.csv).

При K=20 Hyper-Sym использовал до 383,6 МиБ выделенной и 566 МиБ
зарезервированной CUDA-памяти. У TSA — 1 439,6 и 1 672 МиБ.
Фаза оценки в среднем заняла 8,55 мс на готовых признаках у Hyper-Sym
и 40,35 мс с адаптированным энкодером у TSA. Полное время метода
составило 7,73 и 2,33 с, из которых на адаптацию пришлось 7,62 и
2,19 с соответственно. При K=30 пики выделенной памяти — 457,5 МиБ
у Hyper-Sym и 2 099,0 МиБ у TSA. Это замер по одному source seed на
двух доменах. Счётчик Windows shared GPU memory в E40 не снимался.

### E41. Пилот BSCD-FSL при K=5/20/50

На четырёх доменах проверен один эпизод на домен и K для пяти методов,
5-way и 15 query на класс. Манифест сохраняет классы и query между K,
support вложены. Использован source seed 1 из MiniImageNet.
Hyper-Sym использует лимит 250 положительных пар на класс.
Включая загрузку, пилот занял 142,5 с. Среднее время суммы пяти
методов на эпизод при K=5/20/50 составило 2,28 / 10,16 / 16,77 с.

При K=50 пики выделенной CUDA-памяти по четырём доменам составили
625 МиБ у Hyper-Sym и 3 393 МиБ у TSA. Оценка полного прогона
(600 эпизодов на домен и K, пять source seed) составляет около 97 ч
внутри методов, из них 56 ч приходится на K=50. Вариант с 50 эпизодами
на домен и K и пятью seed оценивается примерно в 8 ч внутри методов.
Обучение недостающих source checkpoint и накладные расходы учитываются
отдельно. Пилот служит для оценки времени и памяти.

[Скрипт запуска](scripts/run_bscd_fsl_support.ps1) ·
[Замеры пилота](results/bscd_fsl_support_pilot.csv).
