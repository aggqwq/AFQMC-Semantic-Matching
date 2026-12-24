# 从源码重建实验

以下均在 Linux 服务器项目根目录的 Bash 中执行。命令分阶段提供，上一阶段检查通过再继续。**请使用干净的检出目录**。不要在留有正式实验的目录里重新训练，部分评测脚本会写入同名文件。完整流程不适合 AutoDL 无卡模式。

## 1. 环境与模型

参考配置：Ubuntu 20.04、Python 3.11.18、PyTorch 2.7.1（CUDA 12.6 构建）、Transformers 4.53.3、Gradio 5.49.1、RTX 3080 Ti 12 GB。优化训练需要 CUDA 和 BF16 支持。直接依赖见 [requirements.txt](../requirements.txt)，[环境快照](../locks/environment.txt) 记录正式机包版本，包含平台相关的 CUDA 包，不作为跨平台安装命令。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
bash tools/reproduce.sh prepare
```

已在本目录建立环境时仅需激活。prepare 会检查依赖、重建并校验 AFQMC、运行单元测试，下载和校验下表文件。模型必须在服务器端准备，默认通过 Hugging Face 拉取公开的固定版本。网络受限时，可在服务器通过可信渠道按锁文件放置同名文件，再运行 prepare 校验。保持默认的项目内 weights 目录，勿覆盖为外部路径。

| 模型 | 服务器相对路径 | 文件清单与版本 |
| --- | --- | --- |
| [google-bert/bert-base-chinese](https://huggingface.co/google-bert/bert-base-chinese) | weights/bert/ | [weights.lock.json](../weights.lock.json) |
| [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | weights/qwen/ | [weights.lock.json](../weights.lock.json) |
| [hfl/chinese-macbert-base](https://huggingface.co/hfl/chinese-macbert-base) | weights/macbert/ | [macbert.json](../locks/macbert.json) |

此版本入口使用 `python -m tools.fetch_macbert` 校验 MacBERT 并生成 source.json。保留的 experiments/fetch_mac.py 为原始训练归档代码，不需要再运行。只加载可信来源的权重和序列化模型。

## 2. 在验证集选择规则

```bash
bash tools/reproduce.sh val
cat runs/full/balanced42/selection.json
```

- **基础组**：SVM 使用字符一至二元 TF-IDF 余弦、字符 Jaccard 和长度差。BiLSTM 训练 5 轮。两组基础 BERT 使用 FP32、批量 16、3 轮、学习率 2e-5，区别为训练时是否以 0.5 概率换序。监督基线按验证正类 F1 选阈值。运行名 autodl42。
- **Qwen**：系统消息为 `You are a helpful assistant.`，完整用户模板见 [qwen.txt](../prompts/qwen.txt)。示例数为 0，使用聊天模板，左填充，长度预算 512，批量 32。取最后位置的 0、1 两个词元分值，做二类 Softmax，用 0.5 判断。无随机采样或文本解析。正式运行使用 BF16。
- **优化组**：fast_bert 和 fast_macbert 都用换序概率 0.5、缓存、BF16、融合 AdamW、批量 128、4 轮、峰值学习率 3e-5、预热 10% 后线性衰减。均保存在对应运行名的 bert_swap 子目录。按验证集 Accuracy 与正类 F1 的平均值选择轮次和阈值。
- **融合**：experiments.report 在验证集上比较 13 个规则，保存为 balanced42/selection.json。原五组的独立运行阈值仍保留。每次独立训练都使用当次验证选出的规则，不复制参考结果代替新实验。

## 3. 冻结后运行测试

```bash
bash tools/reproduce.sh test
python tools/summary.py
python tools/paired.py
python autodl_course.py audit
(cd runs/full && sha256sum -c balanced42/experiment.sha256)
```

测试入口检查原始组与优化组的锁定文件，评测全体 2,000 对留出样本，最后调用 `tools/export_studio.py`。该步骤对齐两个优化模型的正逆序记录，重新检查标签和计数，生成 Gradio 使用的两份私有 CSV。不要跳过该步骤或把这些文件推到 GitHub。

| 位置（相对于 runs/full） | 内容 |
| --- | --- |
| autodl42/validation_manifest.json | 原始组验证后锁定的代码、配置和模型摘要 |
| autodl42/evaluation/ | 原五组验证和测试的完整评测记录 |
| fast_bert/、fast_macbert/ | 两组微调检查点、history.json、评测文件 |
| balanced42/experiment.sha256 | 选择规则、优化检查点及实验脚本校验值 |
| balanced42/val.json、test.json | original 保留原阈值，calibrated 是统一校准及融合对照 |
| balanced42/val_selected.csv、test_selected.csv | 网页双向集成逐对得分，含样本编号，禁止提交 |
| balanced42/summary.csv | 本次重建的八方案验证与测试汇总 |
| balanced42/paired.json | [配对重采样和按相似度分组的误差统计](../results/README.md) |

`results/` 是课程实验的参考快照，不会随重跑覆盖。可运行 `python tools/check_results.py` 离线复算参考表。实际重建会因设备及浮点误差产生差异。若新实验的验证优胜规则不同，命令行默认按该次选择运行，网页的“双模型集成”仍专指 `two_fast_mean_sym`，按该规则在本轮验证集上的阈值展示。

## 4. 单对预测与界面

```bash
python -m experiments.predict "如何开通自动还款" "怎么启用自动还款" --device cpu
python -m experiments.predict "如何开通自动还款" "如何关闭自动还款" --model two_fast_mean_sym --device cpu
bash studio_start.sh
```

[网页访问、演示和排错](studio.md)。在资源充足的服务器上，服务启动后可执行 `python -m studio.check` 测试接口。该脚本包括对本次参考示例的判断断言，重训后如有差异应记录实测值。

## 5. 可选吞吐量短测

在新环境完成 prepare 后执行。各组先预热 4 步，再统计 1,024 对的吞吐量。不要把它与包含完整训练、验证及保存的耗时混淆。

```bash
mkdir -p runs/setup
python -m experiments.train_fast --bench --base bert --device cuda
```

结果写入 `runs/setup/benchmark.json`。参考机缓存后 FP32 批量 16 为 316.81 对/秒，BF16 批量 128 为 930.93 对/秒。两组批量和精度都发生了变化。
