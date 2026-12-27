# Agentic IR

复现 [SIEVE](https://arxiv.org/abs/2608.02751) 与 [ITER](https://arxiv.org/abs/2608.27912) 的检索与阅读流程，分别记录文档在哪一步被展示、是否实际读到内容，以及答案是否匹配标注。

## 目前的验证结果

[Qwen3.5-4B 与 LongCat 的同题比较](tools/qwen35_musique/RESULTS.md)覆盖 MuSiQue Structured 的 100 道完整配对题。使用 SIEVE-BM25，两套配置分别答对 9 题和 21 题。4B 的 70 道题运行了 100 步，检索首批并发时还出现了排序差异。报告提供了[逐题指标](tools/qwen35_musique/metrics.csv)和[本地复核方法](tools/qwen35_musique/README.md)。

### LongCat 的 15 题试跑

在 MuSiQue Structured 上，以 LongCat-2.6-Flash-Preview 驱动 SIEVE 的 BM25 版本。2、3、4 跳各选 5 题，按原评分器计算。抽样用于验证流程，尚未完成原论文 Tongyi 模型的全量评测。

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
