# 阶段 3：M3 历史误差实验需求

## 目标

在阶段 2 的数据边界、模型候选、选型规则和评价口径下，同期重跑 M2，并评估加入严格滞后历史误差后的 M3 是否为 RF 和 ARF 提供增量预测信息。

本阶段保存可核对的 M2/M3 描述性比较证据。总体研究结论留到阶段 4。

## 既有上下文与约束

- 输入继续使用阶段 1 生成的 `data/processed/market_m2_m3.csv`，不修改或覆盖该文件。
- 标签继续使用 `price_direction`。
- 阶段 2 原始产物 `artifacts/m2_baseline/` 及结果记录保持不变，只作为 M2 重跑差异核对的参照。
- 日期切分、候选网格、阈值、指标定义、RF 冻结规则和 ARF 按日 Test-Then-Train 规则均以阶段 2 已保存协议为准。
- 目标日实际值、目标日价格、标签和其他事后字段不得参与目标日特征构造、选型、阈值选择或预测。

## 特征白名单

### M2

M2 输入固定为以下六列：

1. `hour`
2. `weekday`
3. `month`
4. `NetLoad`
5. `AvailableThermal`
6. `ReserveMargin`

### M3

M3 输入固定为 M2 六列加以下六列历史误差特征，共 12 列：

1. `LoadError_lag1`
2. `LoadError_mean_7d`
3. `WindError_lag1`
4. `WindError_mean_7d`
5. `SolarError_lag1`
6. `SolarError_mean_7d`

`timestamp` 和 `date` 只用于排序、按日处理和切分；`price_direction` 只用于训练、在线日终更新和离线评价。CSV 中未列入相应白名单的字段不得进入模型。

## 数据切分与共同样本

M2 与 M3 必须使用完全相同的时间戳、标签和固定日期边界，不随机拆分：

| 分区 | 日期 | 日期数 | 行数 |
| --- | --- | ---: | ---: |
| Train | 2025-11-06 至 2026-04-24 | 168 | 16,128 |
| Validation | 2026-04-25 至 2026-05-31 | 36 | 3,456 |
| Test | 2026-06-01 至 2026-07-06 | 36 | 3,456 |

如果任一特征集不能保留上述共同样本，实验必须停止并报告数据合同错误，不得通过删除不同样本继续比较。

## 模型与选型协议

M2 和 M3 分别完整运行相同的 RF 与 ARF 候选网格，不直接沿用阶段 2 已选中的候选。

### RF

- `n_estimators=300`
- `max_depth ∈ {None, 12}`
- `min_samples_leaf ∈ {1, 5}`
- `max_features ∈ {"sqrt", 0.5}`
- `random_state=42`

每个候选用 Train 训练、Validation 评价。选中后用 Train+Validation 重训；Test 期间模型保持冻结，只进行预测。

### ARF

- River 0.24.2
- `n_models ∈ {10, 20}`
- `grace_period ∈ {50, 100}`
- `seed=42`
- 其他参数沿用 River 0.24.2 默认值

每个候选先用 Train 预热，再在 Validation 按完整日期执行 Test-Then-Train。选中后重新初始化，用 Train+Validation 预热；Test 的每个目标日必须先生成全部 96 行预测，再使用当日 96 个标签更新。

RF 和 ARF 在 M2、M3 内分别选型。排序规则依次为 Validation ROC-AUC 降序、F1 降序、候选编号升序。

## 阈值与指标

- 分类阈值固定为 0.5，不进行阈值搜索。
- Test 不参与参数、特征或阈值选择。
- Test 只报告 Accuracy、F1 和 ROC-AUC。
- M2/M3 增量比较以同模型的 ROC-AUC 差值 `M3 - M2` 为主，以 F1 和 Accuracy 差值为辅。
- 比较只作描述性报告，不设置通过阈值，不计算显著性，不声明稳定优势或因果关系。

## M2 同期重跑与差异处理

阶段 3 的 M2 结果必须由本次入口按同一运行条件重新产生，并作为 M3 的直接对照。

将本次 M2 重跑与阶段 2 的 `artifacts/m2_baseline/` 比较：

- 比较 RF、ARF 的选中候选及完整参数；
- 按共同 Test 时间戳比较真实标签、逐样本类别预测和正类概率；
- 比较 Accuracy、F1 和 ROC-AUC；
- 无论是否存在差异，都在结果记录中明确保存核对结论；
- 若存在差异，记录具体字段、样本或指标差值后继续 M3，不把差异本身作为自动中止条件；
- 不覆盖、修正或重写阶段 2 原始产物。

## 实现入口与兼容性

后续实现入口为 `scripts/run_m3_experiment.py`。实现应复用或抽取阶段 2 的切分、候选生成、指标计算、候选排序、RF 冻结和 ARF 日级更新协议，使相同流程可以显式接收 M2 或 M3 白名单。

现有 `scripts/run_m2_baseline.py` 的命令行行为、默认输出位置和产物结构必须保持不变，现有阶段 1、阶段 2 测试必须继续通过。

## 产物

### 平行实验产物

`artifacts/m2_baseline_rerun/` 和 `artifacts/m3_historical_error/` 各自保存以下五类文件：

- `split.json`：输入哈希、固定边界、日期数、样本数及共同样本信息；
- `selection_results.csv`：该特征集下全部 8 个 RF 和 4 个 ARF 候选的 Validation 指标及入选标记；
- `test_predictions.csv`：Test 时间戳、真实标签、RF/ARF 的类别预测和正类概率；
- `metrics.json`：RF/ARF 的 Test 指标和各自选中参数；
- `run_manifest.json`：依赖版本、随机种子、阈值、特征白名单、协议和运行参数。

两个目录必须平行生成，不能把 M2 与 M3 的选型或逐样本结果混写到同一文件。

### 结果记录

`results/2026-08-28-m3-historical-error/` 保存：

- 详细方法与运行条件；
- M2/M3 比较表；
- M2 重跑与阶段 2 原始结果的差异记录；
- 指向两侧产物、输入和测试证据的清单及哈希。

比较表按 RF、ARF 分别记录 M2 与 M3 的 Accuracy、F1、ROC-AUC、三个 `M3 - M2` 差值、两侧选中参数和共同 Test 样本数。

## 明确不做

- 不新增模型、多数类重跑、特征消融、重采样、概率校准或阈值搜索。
- 不创建只含 lag1、只含 7 日均值或按能源类型拆分的 M3 变体。
- 不使用随机切分、Test 反馈或目标日实际信息。
- 不设置 M3 改进门槛，不做置信区间、显著性检验或稳定性声明。
- 不要求第二环境复现、独立实现复算或单独的人工产物审核。
- 不在阶段 3 形成总体研究结论、论文或 PDF。

## 未决事项

无。
