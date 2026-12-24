# 如何阅读实验结果

[汇总表](summary.csv) 为原始运行的八个展示方案，每个方案在验证集（val）与课程留出测试集（test）各一行。指标用 0 到 1 表示。运行 `python tools/check_results.py` 可在项目根目录离线复算两组表的准确率、正类精确率、召回率和 F1，并核对模型与阈值。这个检查不重新推理。

## 文件与口径

- [splits.json](splits.json) 给出清洗计数和划分摘要。[history/](history/) 是五次神经网络训练记录，[benchmark.json](benchmark.json) 是吞吐量短测。
- [selection.json](selection.json) 记录验证集规则和阈值。只对验证集选择规则。后缀 `_sym` 代表对正序和逆序得分求均值后再比较阈值。
- [val.json](val.json) 和 [test.json](test.json) 保留单独运行得到的 original 和重新按验证集综合指标定阈值的 calibrated 对照。汇总表前七个方案按各自原阈值统计，双向集成使用 calibrated 中的 `two_fast_mean_sym`。
- tp、tn 分别为正确判成相近和不同的数量，fp 是误报，fn 是漏报。flip_rate 是换序后预测标签改变的比例。both_correct 表示两种顺序均正确的比例。空白表示该项目未单独记录，不能按零处理。
- 集成综合分取准确率与正类 F1 的算术平均。示例为测试集准确率 (428 + 1084) / 2000 = 75.60%，正类 F1 为 856 / (856 + 300 + 188) ≈ 63.69%。

## 这 7 对差距有多大

[paired.json](paired.json) 用同一批测试题做配对比较。集成相对优化 BERT 改对 79 对、改错 72 对，净多答对 7 对，准确率增加 0.35 个百分点。按样本对有放回重采样 5,000 次，种子 42，准确率差的 95% 百分位区间为 −0.80 至 +1.55 个百分点，正类 F1 差约为 −0.94 至 +2.58 个百分点。两个区间都含零。这项分析仅描述给定模型在留出样本上的不确定性，无法判断多次重训的波动。

overlap 按字符 Jaccard 分四组，左端点为 lower，区间宽度 0.25，最后一组包含 1。每组给出总量、正例数、误报和漏报数。最右组只有 20 对，解读比例需考虑样本量。

完成[完整复现](../docs/reproduce.md)后，在服务器项目根目录运行 `python tools/paired.py`，文件写入 `runs/full/balanced42/paired.json`。只使用逐对预测及对应运行的阈值，不重复加载模型。
