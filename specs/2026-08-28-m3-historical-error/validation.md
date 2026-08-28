# 阶段 3：M3 历史误差实验验证

阶段 3 的规格、实现、自动测试和真实数据验收已于 2026-08-28 完成，并已 fast-forward 合并到 `master`。

## 自动测试

- [x] M3 白名单测试：输入列准确等于六列 M2 加六列历史误差特征，共 12 列；时间、标签和其他字段不能进入模型。
- [x] 共同样本测试：M2 与 M3 的 Train/Validation/Test 日期边界、时间戳、标签、日期数和样本数完全一致，Test 均为 3,456 个唯一时间戳。
- [x] 历史误差回归测试：修改目标日负荷、风电和光伏实际值，不影响同日 M3 特征；阶段 1 的既有测试继续通过。
- [x] RF 冻结测试：最终 RF 在 Test 路径中只预测，不拟合或更新。
- [x] ARF 顺序测试：Validation 和 Test 的每个日期均先完成 96 次预测，才发生当日第一次标签更新。
- [x] 选型测试：M2、M3 内的 RF 和 ARF 都按 Validation ROC-AUC、F1、候选编号独立选型，Test 不参与选择。
- [x] M2 重跑差异测试：能够检测选中参数、逐样本标签/预测/概率和指标差异；检测到差异时生成记录并继续 M3，而不是自动中止。
- [x] 兼容性测试：现有阶段 1、阶段 2 测试继续通过，`scripts/run_m2_baseline.py` 的默认行为和产物结构不变。

实际命令使用 E 盘 Python 3.12.10，并设置 E 盘 `TEMP`、`TMP` 与 `PYTHONDONTWRITEBYTECODE=1`：

```powershell
& 'E:\power forecast\.python312-embed\python.exe' -B -m pytest -q tests `
  --basetemp 'E:\power forecast 2\.tmp\pytest-m3-import-fix'
```

结果为 `14 passed in 1.26s`。第一次真实入口启动发现嵌入式 Python 不自动加入脚本目录；改为按文件路径加载相邻 M2 模块后，上述测试与 `scripts/run_m3_experiment.py --help` 均通过。

## 真实数据验收

- [x] 使用 `data/processed/market_m2_m3.csv` 完整运行一次 `scripts/run_m3_experiment.py`。
- [x] M2 与 M3 各完成 8 个 RF 和 4 个 ARF 候选，并各自恰好选中一个 RF 和一个 ARF 候选。
- [x] `artifacts/m2_baseline_rerun/` 下成功生成并可读取 `split.json`、`selection_results.csv`、`test_predictions.csv`、`metrics.json` 和 `run_manifest.json`。
- [x] `artifacts/m3_historical_error/` 下成功生成并可读取对应五类文件。
- [x] 两侧 `test_predictions.csv` 的 3,456 个时间戳和真实标签逐行一致，概率均位于 `[0, 1]`，类别预测等于固定 0.5 阈值转换结果。
- [x] `results/2026-08-28-m3-historical-error/` 成功生成详细方法、M2/M3 比较表、M2 重跑差异记录和证据清单。
- [x] 比较表按 RF、ARF 保存两侧选中参数、共同 Test 样本数、Accuracy、F1、ROC-AUC 及三个 `M3 - M2` 差值。

真实数据入口为：

```powershell
& 'E:\power forecast\.python312-embed\python.exe' -B scripts\run_m3_experiment.py
```

独立只读验收输出为 `REAL_DATA_VALIDATION_OK`：两侧各 3,456 行、各 12 个候选，保存指标逐项复算一致，证据清单哈希有效，阶段 2 原始五个产物哈希保持不变。

## 结果口径核对

- [x] Test 只报告 Accuracy、F1 和 ROC-AUC，阈值固定为 0.5。
- [x] M3 增量以同模型 ROC-AUC 差值为主要描述，F1 和 Accuracy 差值为辅助描述。
- [x] 结果记录不设置改进门槛，不声明显著性、稳定优势或因果关系。
- [x] M2 重跑与阶段 2 一致或不一致的结论均有具体证据；阶段 2 原始产物未被覆盖或改写。

## 合并前门槛

- [x] 所有上述自动测试和真实数据验收项均有实际运行证据。
- [x] `plan.md`、本文件和 `specs/roadmap.md` 已按证据同步，实施、自动测试、真实数据验证和合并状态没有混写。
- [x] 阶段 3 分支只包含范围内的实现、测试、规格和实验记录；`.tmp/`、`__pycache__/`、Excel 锁文件和 `.idea/` 已忽略，误跟踪文件已删除。

## 不要求的门槛

- 第二环境或全新环境复现。
- 独立实现复算。
- 置信区间或显著性检验。
- 单独的人工产物审核。

## 当前状态

- 规格：已完成。
- 实现：已完成。
- 自动测试：已通过，14 项测试全部通过。
- 真实数据验证：已完成，两个平行产物目录和结果记录均已生成并核对。
- 提交：阶段 3 本体提交为 `8814ebd`；本地文件忽略与误跟踪清理提交为 `445bedc`。
- 合并：已通过 `git merge --ff-only` 合并到 `master`；未执行推送。
