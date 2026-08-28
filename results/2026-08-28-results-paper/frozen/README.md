# 阶段 4 冻结结果

本目录由 `scripts/freeze_results.py` 只读汇总阶段 2、3 的逐样本 Test 产物生成。共同 Test 固定为 3,456 行，阈值为 0.5。脚本不训练、选型、调阈值或修改既有 artifacts。

复核：`python scripts/freeze_results.py --root . --output results/2026-08-28-results-paper/frozen`
