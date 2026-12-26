# Agentic IR

复现 [SIEVE](https://arxiv.org/abs/2608.02751) 与 [ITER](https://arxiv.org/abs/2608.27912) 的检索与阅读流程，分别记录文档在哪一步被展示、是否实际读到内容，以及答案是否匹配标注。

## 目前的验证结果

在 MuSiQue Structured 上，LongCat-2.6-Flash-Preview 分别用三种 SIEVE 排序配置独立完成相同的 15 道题。2、3、4 跳各 5 题，检索范围均为 16,583 篇文档。BM25 沿用首批实测记录，BGE-Base 与融合共增加 30 次完整问答。本组采用替代答题模型，原论文 Tongyi 的全量复现另行评测。

| 排序 | 答对 | EM | F1 | 召回率@10 | 模型调用 | 未命中输入 | 输出 | 净 token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 5/15 | 33.3% | 36.0% | 58.9% | 165 | 110,828 | 5,902 | 116,730 |
| BGE-Base | 5/15 | 33.3% | 38.7% | 61.1% | 227 | 253,041 | 29,049 | 282,090 |
| BM25 + BGE-Base | 3/15 | 20.0% | 33.1% | 63.3% | 252 | 216,357 | 11,890 | 228,247 |

BM25 与 BGE-Base 答对了相同的 5 题。融合在第 7 和第 10 题均检索到了全部标注文档，答案仍未精确匹配。本次 45 条问答共 644 次成功调用，净用量 627,067 token。统计口径为服务端报告的累计输入减去缓存命中输入，再加上生成输出。样本量小且仅运行一轮，结果主要用于诊断流程与估计用量。

[逐题指标](results/musique-longcat-comparison.csv)与[三种配置的核验方式](tools/musique/README.md)可用于离线复算。

### 原始 BM25 小样本按跳数统计

| 跳数 | 答对 | 精确匹配率 | 平均答案 F1 | 文档召回率@10 |
|---|---:|---:|---:|---:|
| 2 | 2/5 | 40.0% | 40.0% | 80.0% |
| 3 | 1/5 | 20.0% | 28.0% | 46.7% |
| 4 | 2/5 | 40.0% | 40.0% | 50.0% |
| 全部 | 5/15 | 33.3% | 36.0% | 58.9% |

[固定题号](repro479/verify04/pilot-15.txt)与[逐题指标](results/musique-longcat-bm25.csv)按同一顺序排列。每题只计首次完成的轨迹。两道题的 27 次搜索因模型将查询写在参数对象外而返回空结果，保留在评测内。31 次阅读中 27 次返回非空内容。文档级相关性标注不能直接说明读到了正确的证据段。

## 复现入口

上游代码通过 Git 子模块固定在 [ielab/skim-search-agent 的 4794575](https://github.com/ielab/skim-search-agent/tree/4794575e5de52251e97b3dd6bb1482f3b142a960)。已有本地检索索引时直接复用。首次检出可执行以下命令。

```sh
git clone --recurse-submodules https://github.com/zhaqian21/agentic-ir.git
cd agentic-ir
git submodule status
```

- [SIEVE 上游说明](https://github.com/ielab/skim-search-agent/blob/4794575e5de52251e97b3dd6bb1482f3b142a960/docs/SIEVE.md)介绍运行环境、结构检索与评分。使用 Python 3.11 和 Java 21 以上版本。
- [ITER 上游说明](https://github.com/ielab/skim-search-agent/blob/4794575e5de52251e97b3dd6bb1482f3b142a960/docs/ITER.md)介绍模型、索引与评测配置。
- 用 Python 3.11 执行下列命令获取并核对 [MuSiQue Structured](https://huggingface.co/datasets/wshuai190/musique-structured) 的固定版本。需要 curl。已有文件会按大小和摘要校验。

```sh
python repro479/download.py
python repro479/audit.py
```

核验目标为 16,583 个文档、2,409 个问题和 5,911 个有效问题–文档对。可选的 `repro479/align.py` 需要另外将[原始 dev 支持段](https://huggingface.co/datasets/dgslibisey/MuSiQue)中的 `musique_ans_v1.0_dev.jsonl` 按 `support-meta.json` 指定的版本保存为 `repro479/support.jsonl`。对齐输出为候选章节。

### 小样本设置

保留结构版查询文件中的第一道 2 跳题。各组其余问题按 `SHA256("42/" + qid)` 升序补至 5 题，再按跳数交错排列。使用上游 `configs/sieve/musique_structured_sieve.yaml`，设置 `strategy=research_snip`、`model.driver=loop`、`agent.max_steps=100`，将 `dataset.only_instances` 指向固定题号文件。每次生成上限 4,000 token，阅读上限 12,000 token。

LongCat 使用[对话接口](https://longcat.chat/platform/docs/zh/api/chat)，关闭思考，温度 0.7、top_p 0.95。只发送模型、消息、生成长度、温度、top_p、stream 和 thinking，停止字符串在客户端处理。未向服务传递随机种子。检索轨迹可离线核对，独立新请求的答案可能变化。

### 早期轨迹分析

`agentic_pilot/extract.py` 从[公开轨迹](https://huggingface.co/datasets/liuqi6777/bcp_search_agent_trajectory)提取文档编号和访问轮次。`agentic_pilot/analyze.py` 还需要将[文档证据标注](https://github.com/texttron/BrowseComp-Plus/blob/main/topics-qrels/qrel_evidence.txt)放在同目录的 `evidence.txt`。此分析按文件顺序做探索性匹配，独立于上表。

## 贡献

后续变更通过独立分支和 Pull Request 提交。请注明实际验证的范围和复现命令。数据集、权重、索引、凭据与完整模型轨迹留在本地。上游代码、模型和数据分别适用各自的许可条件。
