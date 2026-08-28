# 阶段 2：M2 RF/ARF 基准实验实施计划

## 1. 准备入口与数据

- [ ] 创建 `scripts/run_m2_baseline.py`，读取阶段 1 的处理数据。
- [ ] 固定六列 M2 白名单和 Train/Validation/Test 日期边界。
- [ ] 记录输入哈希、分区日期和样本数。

## 2. 完成模型选择

- [ ] 实现多数类基线。
- [ ] 运行 8 个 RF 候选，以 Validation ROC-AUC、F1、候选编号选型。
- [ ] 运行 4 个 ARF 候选；Train 预热后，在 Validation 按日先预测后更新，并按相同规则选型。

## 3. 完成最终测试

- [ ] 用 Train+Validation 重新训练多数类基线和选中的 RF，Test 期间保持固定。
- [ ] 重新初始化选中的 ARF，用 Train+Validation 预热；Test 每日先预测 96 行，再更新。
- [ ] 在同一 Test 样本上计算三类模型的 Accuracy、F1 和 ROC-AUC。

## 4. 保存产物

- [ ] 写出 `split.json`、`selection_results.csv`、`test_predictions.csv`、`metrics.json` 和 `run_manifest.json`。

## 5. 验证并同步状态

- [ ] 添加固定切分、M2 白名单、RF Test 冻结和 ARF 日内更新顺序测试。
- [ ] 运行自动测试和一次真实数据完整实验，确认三类模型及五类产物均成功生成。
- [ ] 根据实际证据更新 `plan.md`、`validation.md` 和 `specs/roadmap.md`；未完成项保持未勾选。

独立指标复算、第二环境复现和单独人工产物审核不作为阶段 2 合并门槛。
