# 阶段 2：M2 RF/ARF 基准实验需求

## 目标

使用阶段 1 生成的 M2 特征，对多数类基线、固定 Random Forest（RF）和按日更新的 Adaptive Random Forest（ARF）进行同口径比较。

本阶段只做 M2 实验。M3 特征和 M3 对比留到阶段 3。

## 数据与切分

- 输入：`data/processed/market_m2_m3.csv`。
- 标签：`price_direction`。
- 模型输入只允许以下六列：`hour`、`weekday`、`month`、`NetLoad`、`AvailableThermal`、`ReserveMargin`。
- 六个 M3 字段以及其他列不得进入模型。
- 按完整日期和时间顺序固定切分，不随机拆分：

| 分区 | 日期 | 日期数 | 行数 |
| --- | --- | ---: | ---: |
| Train | 2025-11-06 至 2026-04-24 | 168 | 16,128 |
| Validation | 2026-04-25 至 2026-05-31 | 36 | 3,456 |
| Test | 2026-06-01 至 2026-07-06 | 36 | 3,456 |

## 模型协议

### 多数类基线

使用 Train+Validation 中的多数类，在 Test 上保持固定。

### RF

- `n_estimators=300`
- `max_depth ∈ {None, 12}`
- `min_samples_leaf ∈ {1, 5}`
- `max_features ∈ {"sqrt", 0.5}`
- `random_state=42`

各候选用 Train 训练、Validation 选型。选中后用 Train+Validation 重训，Test 期间不再更新。

### ARF

- River 0.24.2
- `n_models ∈ {10, 20}`
- `grace_period ∈ {50, 100}`
- `seed=42`
- 其他参数使用默认值

各候选先用 Train 预热，再在 Validation 按日 Test-Then-Train。选中后重新初始化，用 Train+Validation 预热，再对 Test 每日先预测全部 96 行，随后使用当日标签更新。

## 选型与指标

- RF 和 ARF 分别选型。
- 优先选择 Validation ROC-AUC 最高的候选；并列时依次比较 F1 和候选编号。
- 分类阈值固定为 0.5。
- Test 只报告 Accuracy、F1 和 ROC-AUC。
- Test 不参与参数、特征或阈值选择。

## 入口与产物

后续实现入口为 `scripts/run_m2_baseline.py`，默认输出到 `artifacts/m2_baseline/`：

- `split.json`：切分边界、样本数和输入哈希。
- `selection_results.csv`：全部 RF/ARF 候选的 Validation 指标。
- `test_predictions.csv`：时间戳、真实标签及三类模型的预测和概率。
- `metrics.json`：三类模型的 Test 指标和选中参数。
- `run_manifest.json`：依赖版本、随机种子、特征白名单和运行参数。

## 不做

- 不使用 M3 特征。
- 不增加其他模型、特征工程、重采样或阈值搜索。
- 不使用随机拆分或 Test 反馈调参。
- 本次规格工作不实现模型、不提交、不合并。

## 未决事项

无。
