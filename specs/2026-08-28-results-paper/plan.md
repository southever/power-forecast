# 阶段 4+5：结果冻结与中文论文实施计划

所有任务均未开始，按顺序执行。阶段 4 冻结门槛通过前，不得填充论文数值、生成定量图或定稿正文。

## 1. 核对只读输入

- [ ] 记录阶段 2、3 输入的路径、大小和 SHA-256；确认多数类及 M2/M3 的 RF、ARF 使用相同的 3,456 个 Test 时间戳与真实标签。
- [ ] 固定汇总输出的列名、排序、精度、来源标识和异常停止规则；汇总过程不得调用训练、选型或阈值搜索。

## 2. 复算并冻结结果

- [ ] 从逐样本预测复算五组 Accuracy、F1、ROC-AUC，并与已有指标核对；生成 `final_metrics.csv`、`descriptive_differences.csv` 和 `roc_predictions.csv`。
- [ ] 生成 `claim_evidence.csv`、`evidence_manifest.json` 和冻结目录 `README.md`，使每条结论可追溯到指标、预测、输入文件及哈希。

## 3. 通过阶段 4 门槛

- [ ] 运行阶段 1–3 自动测试和真实产物核验，检查共同 Test、指标、差值、哈希及既有产物未被改写。
- [ ] 完成人工口径审核，确认未新增模型、指标、统计检验或因果结论；全部通过后，将冻结目录标记为阶段 5 唯一数值来源。

## 4. 准备论文环境与引用

- [ ] 在 E 盘固定 Python/Matplotlib、缓存和临时目录；核对 XeLaTeX、Biber、`ctexart`、`biblatex-gb7714-2015`、TikZ、Poppler 与中文字体。
- [ ] 检索并逐条核验 RF、ARF、日前—实时价格和预测误差文献，生成 `.bib` 与引用核验记录。

## 5. 生成图件与论文

- [ ] 用 TikZ 绘制实验流程与泄漏边界图；仅从冻结 CSV 生成指标对比、ROC 和 M3−M2 差值图，输出 PDF 与 PNG 并核对数据映射。
- [ ] 用 `ctexart` 完成中文论文，只写入可追溯数值和已核验引用；按 `xelatex → biber → xelatex → xelatex` 编译最终 PDF。

## 6. 验收与合并

- [ ] 自动核对正文、表格和图源数值；用 `pdftotext` 检查内容，用 `pdftoppm` 逐页检查排版，并记录人工审核结果。
- [ ] 根据证据更新本计划、`validation.md` 和 `specs/roadmap.md`；全部门槛通过后提交，并以 `git merge --ff-only` 合并到 `master`。
