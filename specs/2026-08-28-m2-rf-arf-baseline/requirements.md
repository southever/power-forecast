# 阶段 2：M2 RF/ARF 基准实验需求

## 1. 范围与目标

本阶段在阶段 1 已生成并核对的处理数据上，仅使用 M2 特征，建立多数类、固定 Random Forest（RF）和按日在线更新的 Adaptive Random Forest（ARF）基准实验。目标是在相同日期边界、样本集合、分类阈值和测试指标下获得可追溯的阶段 2 结果，并为阶段 3 固定 M2 对照口径。

主要使用者是运行和复核电力价格方向预测实验的研究者。一次完整运行应能回答：在严格日前信息边界内，三类基准模型在冻结测试集上的 Accuracy、F1 和 ROC-AUC 分别是多少。

## 2. 既有合同

- 唯一输入为 `data/processed/market_m2_m3.csv`。该文件由阶段 1 的 `scripts/preprocess_data.py` 生成，不在本阶段修改。
- 标签为 `price_direction`，其中 `RT > DA` 为 1，否则为 0。
- 输入数据应覆盖 2025-11-06 至 2026-07-06 共 240 个完整日期，每日 96 行，共 23,040 行；时间戳不得重复，所需字段不得缺失。
- 所有拆分都按完整日期和时间顺序完成，禁止随机拆分。
- RF 在 Test 开始前完成训练，此后保持固定。
- ARF 对 Validation 和 Test 均按完整日期执行 Test-Then-Train：先生成当日全部 96 行预测，再使用当日已揭示标签更新。
- 目标日价格、实际运行字段和 M3 历史误差字段不得参与特征构造、选型、阈值选择或预测。

## 3. 固定数据边界

| 分区 | 完整日期 | 日期数 | 行数 |
| --- | --- | ---: | ---: |
| Train | 2025-11-06 至 2026-04-24 | 168 | 16,128 |
| Validation | 2026-04-25 至 2026-05-31 | 36 | 3,456 |
| Test | 2026-06-01 至 2026-07-06 | 36 | 3,456 |

该拆分对应 240 个完整日期的 70%/15%/15%。实现必须检查实际日期集合、每日期行数和分区行数；任何不一致均应使运行失败，不得自动改边界或补齐样本。

## 4. 特征与泄漏边界

### 4.1 M2 白名单

模型输入严格限定为以下六列，顺序固定：

1. `hour`
2. `weekday`
3. `month`
4. `NetLoad`
5. `AvailableThermal`
6. `ReserveMargin`

`timestamp` 和 `date` 只用于排序、切分和审计，`price_direction` 只用于训练标签和离线评价。

### 4.2 禁止输入

以下 M3 列即使存在于输入 CSV 中也必须通过白名单排除：

- `LoadError_lag1`
- `LoadError_mean_7d`
- `WindError_lag1`
- `WindError_mean_7d`
- `SolarError_lag1`
- `SolarError_mean_7d`

除六个 M2 白名单字段外，任何新增列均不得自动进入模型。不得从 Test 的标签、指标或类别分布中选择模型、参数、特征或阈值。

## 5. 模型与选择规则

### 5.1 多数类基线

- 使用训练数据中出现次数最多的类别作为固定预测类别。
- 最终 Test 评估前，以 Train+Validation 拟合该基线，然后对整个 Test 保持固定。
- 分类阈值口径与其他模型一致；保存正类预测概率，以支持 ROC-AUC 复算。

### 5.2 Random Forest

- 使用 scikit-learn 的 RF 分类器。
- 固定 `n_estimators=300`、`random_state=42`。
- 小网格为：
  - `max_depth ∈ {None, 12}`；
  - `min_samples_leaf ∈ {1, 5}`；
  - `max_features ∈ {"sqrt", 0.5}`。
- 共 8 个候选。每个候选仅用 Train 拟合，在 Validation 上保持固定并计算选型指标。
- 选中参数后重新以 Train+Validation 拟合最终 RF；Test 期间不得调用任何训练或更新操作。

### 5.3 Adaptive Random Forest

- 使用 River 0.24.2 的 ARF 分类器。
- 固定 `seed=42`；除下列网格参数外均使用 River 0.24.2 默认值：
  - `n_models ∈ {10, 20}`；
  - `grace_period ∈ {50, 100}`。
- 共 4 个候选。每个候选重新初始化后，按时间顺序使用 Train 预热，再对 Validation 逐日执行先预测全部 96 行、后更新的 Test-Then-Train。
- 选中参数后重新初始化最终 ARF，按时间顺序使用 Train+Validation 预热，再对 Test 逐日执行相同的 Test-Then-Train 协议。
- 同一目标日内，任何一行的标签均不得在该日 96 行预测全部完成前用于更新。

### 5.4 选型与分类规则

- RF 和 ARF 分别在各自候选中选型，不跨模型族选择单一胜者。
- 主选型指标为 Validation ROC-AUC，数值较高者优先。
- ROC-AUC 完全相同时，先比较 Validation F1，仍相同时选择候选编号较小者。
- 候选编号必须由实现中的固定网格顺序确定并保存，避免依赖运行时集合顺序。
- 所有模型的分类阈值固定为 0.5，不使用 Validation 或 Test 重新选择阈值。
- Validation 可保存 Accuracy 作为审计信息，但不得改变上述选型顺序。

## 6. 运行接口

后续实现入口固定为：

```powershell
python scripts/run_m2_baseline.py
```

默认输入为 `data/processed/market_m2_m3.csv`，默认输出目录为 `artifacts/m2_baseline/`。实现可以提供显式输入、输出和运行参数选项，但默认值必须复现本规格；实际参数必须写入运行清单。

当输入不存在、字段合同不符、日期边界不符、每日不是 96 行、时间戳重复、所需值缺失、标签不为二元值或依赖版本不符合锁定要求时，脚本必须非零退出，并且不得把不完整结果当作成功产物。

## 7. 必需产物

一次成功运行必须写出以下五类产物：

### 7.1 `split.json`

记录输入路径、输入文件 SHA-256、时间粒度、每日期行数，以及 Train、Validation、Test 的起止日期、日期数和行数。

### 7.2 `selection_results.csv`

逐候选记录模型族、候选编号、完整参数、Validation 样本数、Accuracy、F1 和 ROC-AUC，以及是否入选。文件必须包含全部 8 个 RF 和 4 个 ARF 候选。

### 7.3 `test_predictions.csv`

每个 Test 样本恰好一行，至少包含：

- `timestamp`
- `price_direction`
- `majority_prediction`、`majority_probability`
- `rf_prediction`、`rf_probability`
- `arf_prediction`、`arf_probability`

行顺序必须与 Test 时间顺序一致；分类列只含 0/1，概率列位于 `[0, 1]`。

### 7.4 `metrics.json`

记录三类最终模型在同一组 3,456 个 Test 样本上的 Accuracy、F1 和 ROC-AUC，并记录 RF、ARF 的选中候选编号和完整参数。不得加入 Test 之外的数据来计算这些指标。

### 7.5 `run_manifest.json`

记录运行时间、Python 及关键依赖版本、随机种子、分类阈值、六列 M2 白名单、输入与输出路径、命令行参数，以及模型和每日更新协议的标识。

JSON 必须使用标准可解析格式；CSV 必须包含表头。产物应先完成全部计算与合同检查，再作为一组成功结果写入默认目录，避免把部分文件误认为完整运行。

## 8. 验收结果

阶段 2 实现完成后应满足：

- 三类模型在完全相同的 Test 时间戳与标签上生成预测；
- RF 的 Test 预测全过程没有拟合或更新；
- ARF 每个 Test 日均先生成 96 次预测，再执行当日更新；
- Test 仅报告 Accuracy、F1 和 ROC-AUC；
- 五类产物足以追溯数据边界、输入哈希、候选选择、逐样本预测、最终指标和运行环境。

## 9. 明确排除

- 不使用六列 M3 历史误差特征；M3 实验属于阶段 3。
- 不新增其他模型、特征工程、重采样、概率校准或阈值搜索。
- 不使用随机拆分、交叉验证或 Test 反馈调参。
- 不实现数据库、服务、界面、实验平台或生产部署。
- 本次规格工作不实现模型、不运行阶段 2 实验、不提交、不合并。

## 10. 未决事项

无。
