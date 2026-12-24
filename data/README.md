# AFQMC 数据与划分记录

原始数据为蚂蚁金融语义相似度语料 AFQMC（Ant Financial Question Matching Corpus），从 [CLUE 官方项目](https://github.com/CLUEbenchmark/CLUE)的[原始下载地址](https://storage.googleapis.com/cluebenchmark/tasks/afqmc_public.zip)取得。仓库不含原始 ZIP、处理后的语料或逐条预测。

## 数据从哪里来

- 原始文件 `raw/afqmc_public.zip`，SHA-256 为 `5a4cb1556b833010c329fa2ad2207d9e98fc94071b7e474015e9dd7c385db4dc`。已与 [PaddleNLP 镜像](https://bj.bcebos.com/paddlenlp/datasets/afqmc_public.zip)逐字节校验。
- 原包 train.json 有 34,334 对，dev.json 有 4,316 对。test.json 的 3,861 对只有问句和编号，没有真实标签，未参与本地打分。
- [ModelScope 的 AFQMC 数据卡](https://www.modelscope.cn/datasets/modelscope/afqmc)标示 CC BY 4.0。CLUE 原始 ZIP 自身未附许可文件。请保留作者、来源和处理记录，按原项目与学校规定用于课程实验。项目的 .gitignore 已排除原始数据、处理数据、逐条预测与权重。发布仓库时保留数据说明、获取脚本和可公开的汇总结果，勿直接把整个私人项目包公开上传。
- 相关论文为 Xu 等的 [CLUE: A Chinese Language Understanding Evaluation Benchmark](https://aclanthology.org/2020.coling-main.419/)。

## 清洗与划分

把句内连续空白压为一个空格，去掉首尾空白。不删除数字、否定词和标点。只在查重时对两句排序。相同无序问句对若有冲突标签则整组剔除，否则保留原顺序的第一条。优先保留开发集，移除训练集与开发集的交叉重复。

本版训练集移除 2 条重复，未发现空句、冲突标签或与开发集重叠的问句对。对剩余 34,332 对按类别分层，按照 SHA-256(42|原始样本编号) 排序，按类别比例取 2,000 对为独立课程测试集。官方开发集作为验证集。相同单句仍可能出现在不同问句对中。这里保证的是相同或反序的整对样本不会跨集合。

| 文件 | 来源 | 总数 | 标签 1 | 标签 0 |
| --- | --- | ---: | ---: | ---: |
| processed/train.jsonl | 原始训练集剩余部分 | 32,332 | 9,957 | 22,375 |
| processed/val.jsonl | 官方开发集 | 4,316 | 1,338 | 2,978 |
| processed/test.jsonl | 从训练集独立留出 | 2,000 | 616 | 1,384 |

每行一个 JSON 对象。id 为来源和从 0 开始的行号，a、b 为原序问句，y=1 表示相同或相近意图，y=0 表示不同。统计和文件校验值见 processed/stats.json。课程测试成绩与官方榜单不直接可比。


## 重建数据

在项目根目录的服务器终端执行 `python prepare_data.py`。程序优先检查本地 data/raw/afqmc_public.zip，缺失时才请求官方地址和备用镜像。请先确认有权访问和使用。原始包校验失败时不要跳过校验。

运行后，比较生成的 data/processed/stats.json 与 [课程实验划分摘要](../results/splits.json)。在项目根目录执行 `python -m unittest discover -s tests -v` 验证划分、不重叠条件和模型对称性等约束。
