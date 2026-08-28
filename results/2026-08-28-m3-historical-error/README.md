# 阶段 3：M3 历史误差实验结果记录

## 1. 范围与方法

本次实验同期重跑 M2，并在完全相同的 Train/Validation/Test 时间戳、标签、候选网格、0.5 阈值和评价口径下运行 M3。M3 只在 M2 六列基础上加入六列严格滞后的负荷、风电和光伏历史预测误差。

- 输入：`E:\power forecast 2\data\processed\market_m2_m3.csv`
- 输入 SHA-256：`ae81ad90863973deb3212b140a360406a967e1c80e2823240a811f17eeec58ed`
- Train：2025-11-06 至 2026-04-24，16,128 行
- Validation：2026-04-25 至 2026-05-31，3,456 行
- Test：2026-06-01 至 2026-07-06，3,456 行
- RF：Test 期间冻结
- ARF：每日先预测全部 96 行，再使用当日标签更新
- 选型：Validation ROC-AUC、F1、候选编号

M2 重跑继续选中 RF-08（`max_depth=12`、`min_samples_leaf=5`、`max_features=0.5`）和 ARF-02（`n_models=10`、`grace_period=100`）。M3 选中 RF-06（`max_depth=12`、`min_samples_leaf=1`、`max_features=0.5`）和 ARF-01（`n_models=10`、`grace_period=50`）。完整参数及所有候选的 Validation 指标分别保存在两侧 `selection_results.csv` 和 `metrics.json`。

## 2. M2 重跑核对

M2 重跑与阶段 2 保存结果的核对状态为 `identical`。详细的参数、逐样本预测、概率和指标差异保存在 `m2_rerun_difference.json`。该核对不覆盖阶段 2 原始产物，检测到差异也不会自动中止 M3。

## 3. M2/M3 Test 描述性比较

| 模型 | M2 Accuracy | M3 Accuracy | 差值 | M2 F1 | M3 F1 | 差值 | M2 ROC-AUC | M3 ROC-AUC | 差值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rf | 0.565683 | 0.541088 | -0.024595 | 0.155318 | 0.129528 | -0.025790 | 0.525282 | 0.540440 | +0.015158 |
| arf | 0.562789 | 0.597801 | +0.035012 | 0.460550 | 0.471884 | +0.011335 | 0.562562 | 0.591132 | +0.028571 |

主要比较量是同模型的 ROC-AUC 差值，F1 和 Accuracy 差值用于补充描述。这些数值只反映本次固定 Test 时间段，不设改进门槛，不进行显著性检验，也不用于声明稳定优势或因果关系。

## 4. 产物位置

- M2 同期重跑：`E:\power forecast 2\artifacts\m2_baseline_rerun`
- M3 历史误差：`E:\power forecast 2\artifacts\m3_historical_error`
- 机器可读比较：`m2_m3_comparison.csv`
- M2 重跑差异：`m2_rerun_difference.json`
- 文件哈希与运行环境：`evidence_manifest.json`

## 5. 解释边界

本阶段没有特征消融、阈值搜索、重采样、置信区间、显著性检验或第二环境复现。总体研究结论留到阶段 4。

## 6. 验证证据

- 阶段 1 至阶段 3 自动测试：`14 passed in 1.26s`。
- 独立只读真实数据验收：`REAL_DATA_VALIDATION_OK`。
- 两侧各有 12 个 Validation 候选、3,456 个唯一 Test 时间戳；时间戳和标签逐行一致。
- 保存的 Accuracy、F1 和 ROC-AUC 已从逐样本预测重新计算一致。
- 阶段 2 原始五个产物的 SHA-256 在本次运行前后保持不变。
