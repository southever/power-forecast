# 阶段 2：M2 RF/ARF 基准实验结果记录

## 1. 记录目的

本目录保存阶段 2 的方法、运行条件、验证过程和实验结果，供阶段 4 汇总分析及最终中文报告使用。本记录只整理已经生成并核对的证据，不重新选择模型，不修改实验产物，也不引入 M3 结果。

记录时间：2026-08-28 16:24:52（Asia/Shanghai）。

证据采集时的 Git 状态：

- 分支：`feature/2026-08-28-m2-rf-arf-baseline`
- HEAD：`01580c1679b3361c838da8a3586ba92289a7bcdd`
- HEAD 提交时间：2026-08-28 16:21:37（Asia/Shanghai）
- HEAD 提交说明：`ok`

## 2. 实验目标与范围

阶段 2 评估六个 M2 日前特征对 `price_direction` 的预测能力，并在相同样本、日期边界、阈值和指标口径下比较：

- 多数类基线；
- 测试期保持固定的 Random Forest（RF）；
- 按完整日期执行 Test-Then-Train 的 Adaptive Random Forest（ARF）。

标签定义为：

\[
\text{price\_direction}=\mathbb{1}(RT>DA)
\]

本阶段没有使用 M3 历史误差特征，没有增加其他模型、重采样、概率校准或阈值搜索。Test 标签和 Test 指标没有参与特征、参数或阈值选择。

## 3. 数据与时间边界

### 3.1 输入

- 文件：`data/processed/market_m2_m3.csv`
- SHA-256：`ae81ad90863973deb3212b140a360406a967e1c80e2823240a811f17eeec58ed`
- 总样本数：23,040
- 完整日期数：240
- 时间粒度：15 分钟
- 每日样本数：96
- 总日期范围：2025-11-06 至 2026-07-06

### 3.2 M2 特征白名单

模型输入严格限定为：

1. `hour`
2. `weekday`
3. `month`
4. `NetLoad`
5. `AvailableThermal`
6. `ReserveMargin`

`timestamp` 和 `date` 只用于排序与切分，`price_direction` 只用于训练和离线评价。输入 CSV 中的六个 M3 字段没有进入模型。

### 3.3 固定切分与标签分布

切分按完整日期和时间顺序完成，没有随机打乱。

| 分区 | 日期范围 | 日期数 | 样本数 | 标签 0 | 标签 1 | 正类比例 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Train | 2025-11-06 至 2026-04-24 | 168 | 16,128 | 9,028 | 7,100 | 0.440228 |
| Validation | 2026-04-25 至 2026-05-31 | 36 | 3,456 | 2,485 | 971 | 0.280961 |
| Test | 2026-06-01 至 2026-07-06 | 36 | 3,456 | 1,957 | 1,499 | 0.433738 |

Validation 的正类比例低于 Train 和 Test。该差异是解释 Validation 与 Test 表现变化时必须保留的实验条件，但现有实验不能证明模型表现变化由类别比例变化单独造成。

## 4. 方法

### 4.1 多数类基线

多数类由 Train+Validation 确定。Train+Validation 的正类比例为 0.412122，因此固定预测类别为 0；保存的正类概率为 0.412122。Test 上共有 0 个正类预测。

### 4.2 RF

RF 使用 scikit-learn。固定参数为：

- `n_estimators=300`
- `random_state=42`

网格参数为：

- `max_depth ∈ {None, 12}`
- `min_samples_leaf ∈ {1, 5}`
- `max_features ∈ {"sqrt", 0.5}`

共 8 个候选。每个候选只在 Train 上拟合，在 Validation 上计算 Accuracy、F1 和 ROC-AUC。先按 ROC-AUC 降序选择；完全并列时依次比较 F1 和候选编号。选中参数后，使用 Train+Validation 重新拟合最终 RF，Test 期间只预测、不更新。

### 4.3 ARF

ARF 使用 River 0.24.2。固定参数为 `seed=42`，网格参数为：

- `n_models ∈ {10, 20}`
- `grace_period ∈ {50, 100}`

其余参数使用 River 0.24.2 默认值，共 4 个候选。每个候选重新初始化后，按时间顺序使用 Train 预热；Validation 的每个目标日先生成全部 96 行预测，再用当日 96 个标签更新。选型规则与 RF 相同。

最终 ARF 重新初始化后，用 Train+Validation 按时间顺序预热；Test 同样按日执行 96 行全部预测后再更新。任何目标日的标签都没有进入该日预测。

### 4.4 指标与阈值

- 分类阈值固定为 0.5。
- Validation 指标用于 RF 和 ARF 各自选型。
- Test 正式报告 Accuracy、F1 和 ROC-AUC。
- 三类模型使用相同的 3,456 个 Test 时间戳和真实标签。

## 5. 运行条件

实验产物生成时间：2026-08-28 16:18:13（Asia/Shanghai，对应清单中的 `2026-08-28T08:18:13.088890+00:00`）。

运行环境：

- 操作系统：Windows
- Python 可执行文件：`E:\power forecast\.python312-embed\python.exe`
- Python：3.12.10
- NumPy：2.3.5
- pandas：2.3.3
- scikit-learn：1.8.0
- River：0.24.2
- pytest：9.0.2
- `TEMP`、`TMP`：设置到 `E:\power forecast 2\.tmp`

工作区 `.venv` 指向已经失效的 C 盘 Python 3.13，本次没有使用该环境，也没有在 C 盘创建新环境或中间产物。

实验入口：

```powershell
$env:TEMP='E:\power forecast 2\.tmp'
$env:TMP='E:\power forecast 2\.tmp'
$env:PYTHONDONTWRITEBYTECODE='1'
& 'E:\power forecast\.python312-embed\python.exe' -B scripts\run_m2_baseline.py
```

## 6. Validation 候选结果

### 6.1 RF 候选

| 候选 | max_depth | min_samples_leaf | max_features | Accuracy | F1 | ROC-AUC | 入选 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| RF-01 | None | 1 | sqrt | 0.546586 | 0.335735 | 0.498204 | 否 |
| RF-02 | None | 1 | 0.5 | 0.543692 | 0.338784 | 0.503320 | 否 |
| RF-03 | None | 5 | sqrt | 0.595486 | 0.325290 | 0.514876 | 否 |
| RF-04 | None | 5 | 0.5 | 0.571759 | 0.329710 | 0.515311 | 否 |
| RF-05 | 12 | 1 | sqrt | 0.622685 | 0.293608 | 0.504613 | 否 |
| RF-06 | 12 | 1 | 0.5 | 0.638889 | 0.300448 | 0.514213 | 否 |
| RF-07 | 12 | 5 | sqrt | 0.653067 | 0.299240 | 0.513998 | 否 |
| RF-08 | 12 | 5 | 0.5 | 0.634549 | 0.287648 | 0.517877 | 是 |

RF-08 的 Validation ROC-AUC 最高，因此入选。最终参数为 `n_estimators=300`、`max_depth=12`、`min_samples_leaf=5`、`max_features=0.5`、`random_state=42`。

### 6.2 ARF 候选

| 候选 | n_models | grace_period | Accuracy | F1 | ROC-AUC | 入选 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| ARF-01 | 10 | 50 | 0.654225 | 0.253592 | 0.475896 | 否 |
| ARF-02 | 10 | 100 | 0.635995 | 0.229167 | 0.477534 | 是 |
| ARF-03 | 20 | 50 | 0.640046 | 0.202564 | 0.467848 | 否 |
| ARF-04 | 20 | 100 | 0.643229 | 0.213146 | 0.467236 | 否 |

ARF-02 的 Validation ROC-AUC 最高，因此入选。最终参数为 `n_models=10`、`grace_period=100`、`seed=42`。四个 ARF 候选的 Validation ROC-AUC 均低于 0.5；这一结果应在最终报告中保留，不能只呈现 Test 结果。

## 7. Test 结果

Test 只进行一次正式评价，未用于重新选择参数或阈值。

| 模型 | Accuracy | F1 | ROC-AUC | 正类预测数 | 正类概率范围 |
| --- | ---: | ---: | ---: | ---: | --- |
| 多数类 | 0.566262 | 0.000000 | 0.500000 | 0 | 0.412122–0.412122 |
| RF-08 | 0.565683 | 0.155318 | 0.525282 | 278 | 0.017516–0.869783 |
| ARF-02 | 0.562789 | 0.460550 | 0.562562 | 1,302 | 0.023367–0.890091 |

可直接由结果支持的比较如下：

- 多数类基线的 Accuracy 为 0.566262，在三者中最高；比 RF 高 0.000579，比 ARF 高 0.003472。
- RF 的 Accuracy 与多数类基线接近，F1 为 0.155318，ROC-AUC 为 0.525282。
- ARF 的 Accuracy 为 0.562789，低于多数类基线和 RF；其 F1 为 0.460550、ROC-AUC 为 0.562562，在三者中最高。
- ARF 的 ROC-AUC 比 RF 高 0.037280，F1 高 0.305232。当前阶段没有置信区间、重复试验或显著性检验，因此这些差值只能作为本次固定 Test 上的观察结果。
- ARF 在 Validation 上的 ROC-AUC 为 0.477534，在 Test 上为 0.562562；结合三个分区的标签比例变化，结果显示时间分区间表现并不稳定。现有证据不足以确定变化原因。

## 8. 验证过程

### 8.1 自动测试

测试覆盖：

1. 固定日期切分及 168/36/36 日、16,128/3,456/3,456 行；
2. 六列 M2 白名单，排除 M3 和额外字段；
3. RF 的 Test 路径只调用预测，不调用拟合或更新；
4. ARF 每日 96 次预测全部发生在当日第一次更新之前；
5. 阶段 1 的三项预处理回归测试。

最新复跑命令：

```powershell
& 'E:\power forecast\.python312-embed\python.exe' -B -m pytest -q tests `
  --basetemp 'E:\power forecast 2\.tmp\pytest-record'
```

结果：`7 passed in 1.00s`。

### 8.2 真实数据运行核对

完整运行确认：

- 8 个 RF 候选和 4 个 ARF 候选均有 Validation 记录；
- 每个模型族恰好选中 1 个候选；
- `test_predictions.csv` 有 3,456 行和 3,456 个唯一时间戳，按时间升序排列；
- 三类模型的预测均等于各自正类概率按 0.5 阈值转换的结果；
- 所有概率均位于 `[0, 1]`；
- 从 `test_predictions.csv` 重新计算 Accuracy、F1、ROC-AUC，与 `metrics.json` 的保存值逐项一致；
- `split.json` 中保存的输入 SHA-256 与当前输入文件一致；
- `run_manifest.json` 中的特征列表严格等于六列 M2 白名单。

该核对确认保存产物内部一致，但不等同于第二环境复现或独立实现复算。

## 9. 产物索引与哈希

原始实验产物位于 `artifacts/m2_baseline/`。本目录只保存结果记录，不复制或改写产物。

| 文件 | 用途 | 字节数 | SHA-256 |
| --- | --- | ---: | --- |
| `split.json` | 输入哈希与固定切分 | 626 | `6e19fa9d6c894606cba10d35868cd75dda111b5fffba642d06a118df46bb513a` |
| `selection_results.csv` | 12 个候选的 Validation 结果 | 2,123 | `3abcef5013d225050110f0441ea10fe13c094522b8e21b9cc9fdb506bbbd1026` |
| `test_predictions.csv` | 3,456 个 Test 样本的逐样本预测 | 300,146 | `06e842f635b2713d37dcd77e504d8aa3821bea65b451510a9876661fc737e79c` |
| `metrics.json` | Test 指标与选中参数 | 751 | `01de72d5ec50b72e98f69ab7af46d526141ef8b7de6b57cd898478ed9fb66a65` |
| `run_manifest.json` | 软件版本、种子、特征与协议 | 665 | `5df3a1715263a5a0eb275a2f53bd9bf42f677bcbd25d4ea80fc142299ca6b22c` |

机器可读的相同证据保存在本目录的 `evidence_manifest.json`。

## 10. 限制条件

- 当前结论来自一个固定的时间顺序 Train/Validation/Test 切分，没有重复切分或滚动回测。
- 没有对 Test 指标计算置信区间，也没有执行模型间显著性检验。
- 没有在第二个隔离环境中完整重跑实验。
- 没有把独立实现复算或人工产物审核设为阶段 2 门槛。
- Validation 与 Test 的标签比例不同，两个时间段上的指标不可解释为稳定的长期性能。
- 本阶段只评估 M2。M3 是否带来增量信息尚未验证。
- 结果支持同一数据边界下的关联性比较，不支持因果判断，也不能据此声称 ARF 在所有时间段稳定优于 RF。

## 11. 可用于最终报告的审慎表述

在固定的完整日期切分和统一阈值下，M2 特征对应的 RF 与 ARF 在 Test 上均获得了高于 0.5 的 ROC-AUC，其中 ARF-02 的 ROC-AUC 为 0.562562，RF-08 为 0.525282。ARF-02 的 F1 为 0.460550，高于 RF-08 的 0.155318，但其 Accuracy 为 0.562789，略低于多数类基线的 0.566262。ARF 候选在 Validation 上的 ROC-AUC 均低于 0.5，且 Train、Validation、Test 的正类比例存在变化，因此当前结果应描述为本次固定时间区间内的观察，不宜推断为稳定优势。M3 的增量价值需在阶段 3 使用相同边界和模型协议继续验证。
