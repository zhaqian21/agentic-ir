# 在 MuSiQue 上验证 Qwen3.5 与 SIEVE-BM25

[100 题结果与局限](RESULTS.md) · [逐题指标](metrics.csv) · [按跳数汇总](summary.json)

这里用 Qwen3.5 替换答题模型，保留 [SkimSearchAgent 固定版本](https://github.com/ielab/skim-search-agent/tree/4794575e5de52251e97b3dd6bb1482f3b142a960) 的原始 `research_snip` 策略、提示、工具解析、Lucene 检索和官方评分。报告归类为替代模型验证。上游配置及代码不作修改。

## 选择样本

[固定清单](paired.ids) 是[此前三种检索方式的 100 道完整配对题](https://github.com/zhaqian21/agentic-ir/blob/d0d183c9a37be076bf56d6070bcb817073e40a2a/tools/musique/README.md)。二、三、四跳各 34、33、33 题，沿用此前为第 68、89 题选定的同跳数补题。固定名单后不再因答错或答不出来而换题。每道题按题号配对，问句可能相同。队列按上游数据文件顺序过滤，导出表恢复清单顺序。

运行需要 Python 3.11 以上、已安装固定上游项目的评测环境、Java、已有 MuSiQue Structured 语料、分词缓存和对应的结构化 Lucene 索引。以下命令从仓库根目录执行。每次新试验使用独立的输出目录。

```sh
export EXP="$PWD/runs/qwen35-trial"
export MODEL="Qwen/Qwen3.5-4B"
export DATA="$PWD/repro479/data/musique_structured"
export INDEX="$PWD/repro479/indexes"
export STAGE="$EXP/paired"
python tools/qwen35_musique/cohort.py "$DATA" "$EXP/plan" --paired
```

完整数据集另用一个计划目录。省略 `--paired` 产生 3 题试跑和 2,406 题后续批次。支持用 `--parts 2` 预先生成互斥分片，也可用 `--tail N` 单独划出末尾 N 道题。各个分片在独立阶段目录运行，所有分片合计只计一次试跑。使用不同硬件时应另行保留分片和硬件对应关系。

## 自托管推理与计量

使用 vLLM 0.35.0 的文本推理服务。权重和分词器需预先放入 Hugging Face 缓存，启动器开启离线模式。4B 和 9B 的版本号在 [audit.py](audit.py) 中固定。推理服务和计量入口均只监听本机。以下示例仅适用于显存充足且 GPU 独占的情形，如更改显存占比，两个进程的 `--memory` 应保持一致。

```sh
python tools/qwen35_musique/relay.py serve --model "$MODEL" --directory "$STAGE"
```

待模型可用后，在共享相同环境变量的另一终端中运行计量入口。它会核对服务所报模型、上下文、缓存精度和容量。服务元数据和计量回执留在本地。

```sh
python tools/qwen35_musique/relay.py relay --model "$MODEL" --directory "$STAGE"
```

- BF16 权重，KV 精度跟随模型，原生 262,144 上下文。启用前缀缓存，关闭思考。默认显存占比为 98%，单批最多 16,384 个 token，并行序列上限为 64。
- [请求调度](admission.py) 按上次实际输入长度、消息字节增量、缓存块和循环层状态估算当前工作集。优先延续较早开始的对话，长请求过多时排队。调度只决定何时发送，发给模型的请求体保持原样。
- 可用可选文件 `$STAGE/resident.json` 调整估算余量，例如 `{"fraction":0.71,"state_blocks":10}`。这里的比例作用于调度器估算，vLLM 显存配置仍由 `--memory` 控制。实际调度上限、排队时长和在途请求数写入每条回执。
- 上游的预算收尾有独立调用。计量分别记录主循环、预填答案和备用收尾。净 token 为输入减缓存命中再加输出。该值随模型分词器、缓存服务和调度变化，跨服务比较同时查看原始输入、输出和检索次数。

## 执行上游策略

在评测环境里运行。将 `TIKTOKEN_CACHE_DIR` 指向已有缓存，提前核对分词器为 `o200k_base`。本地请求使用占位值，计量入口仅转发 JSON 正文。命令假设已有索引可用。

```sh
export OPENAI_API_KEY=local
export AGENT_SEARCH_DATA="$PWD/repro479/data"
export AGENT_SEARCH_REQUIRE_TIKTOKEN=1
export LLM_EMPTY_RETRIES=1
export LLM_THINK_CONTINUATIONS=0
export NO_PROXY=localhost,127.0.0.1
(
  cd repro479/src || exit 1
  python -m agent_search.cli run configs/sieve/musique_structured_sieve.yaml \
    strategy=research_snip dataset.only_instances="$EXP/plan/paired.ids" \
    model.name="$MODEL" model.policy=llm model.backend=api model.driver=loop \
    model.api_base=http://127.0.0.1:8101/v1 model.thinking=false \
    model.seed=42 model.temperature=0.7 model.top_p=0.95 model.presence_penalty=1.1 \
    model.retry_attempts=1 model.timeout_s=14400 model.max_tokens=4000 \
    agent.ctx_tokens=230000 agent.ctx_window=262144 agent.ctx_stop_frac=0.9 \
    agent.max_steps=100 evaluation.workers=64 output.index_root="$INDEX" \
    output.rebuild=false output.results_dir="$STAGE/run"
)
```

上游每次完成一道题就将结果写入 `run/rows.jsonl`。相同运行目录恢复时跳过完整题号。如果中断时存在只完成部分回合的题目，先保留原始文件并把不属于最终路径的模型回执另列为中断开销。计量脚本在回执与最终轨迹不一致时会报错。

## 离线复核

以下命令只读本地结果。复核脚本核对语料指纹与配置，用原题的标注答案和支撑文档重新计算 EM、F1 和 Recall@10，并用服务回执核对主循环和两种收尾的用量。上游在问题前加了日期，复核时按日期还原问题摘要。全量语料中有不同题号的同文问句，这种情况下合计核对同文问句的用量，评分仍按题号分开。缺题、重复题号与回执不匹配均拒绝输出完整结果。全量时去掉 `--paired`，在命令末尾依次传入试跑和其他分片的目录。

```sh
python tools/qwen35_musique/audit.py --data "$DATA" --model "$MODEL" \
  --output "$EXP/report" --paired "$STAGE"
python -m unittest discover -s tools/qwen35_musique -v
```

表中 `calls` 只计主循环，另外的预算收尾调用见 `phases`。所有成功回执的输入、缓存和输出都计入净用量。`at_step_limit` 统计主循环达到 100 步的题目，最后一步主动答题也计入。停止原因单独统计。

`repeated_actions` 用来诊断循环。移除预算提示后，如果最近 1、2 或 3 步搜索或阅读与紧前的一段逐步相同，给当前这一步计一次。操作名、参数、命中文档、已读文档和返回文本必须全部相同。无效调用另计。该统计在答题结束后进行，不会改变策略或生成结果。

答题模型的采样、硬件和动态批处理均可能影响独立复跑的轨迹。保存实际运行的版本、调度参数和原始回执。公开表只保留题号和评测指标。

## 首轮并发检索诊断

下面的检查取首轮中最早收到模型回复的 64 条搜索，重用已保存的查询和本机 Lucene 索引。已有回执若从旧任务复制，需在 `reused-rows.json` 的 `rows` 列出题号。两次命令分别启动全新 Python 进程。第一组直接并发，第二组在同一进程先做一次串行搜索预热。每组接着做两轮串行和三轮并发。既检查命中文档的顺序，也对照返回文本的哈希。诊断不调用答题模型。

```sh
export PYTHONPATH="$PWD/repro479/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 BQL_DENSE=0
python tools/qwen35_musique/startup.py --index "$INDEX" --width 64 \
  --output "$EXP/cold.json" "$STAGE"
python tools/qwen35_musique/startup.py --index "$INDEX" --width 64 \
  --warm-up --output "$EXP/warm.json" "$STAGE"
```

预热只影响当前进程。先运行检查再另启进程做评测时，评测仍然从冷启动开始。原始在线轨迹与固定查询回放分开保存，重放命中文档的变化无法推算重新答题的准确率。

## 可选的同进程预热

上面发布的 4B 成绩采用冷启动。要单独验证预热条件，先选新的 `$EXP` 路径并按相同方法准备清单、模型服务与计量入口。在“执行上游策略”的子进程里，把原命令从 `python -m agent_search.cli run` 到 YAML 文件的部分换成下面这行，保留其后全部参数。

```sh
python ../../tools/qwen35_musique/warm_eval.py --log "$STAGE/priming.jsonl" configs/sieve/musique_structured_sieve.yaml \
```

启动器使用固定版本 CLI 解析的参数和环境。在评测进程打开已存在的 MuSiQue 索引后，先用独立的空白工具状态搜索一次 `music`，取前两篇，丢弃临时状态，再进入正式评测。此搜索不调用答题模型，返回内容不进入任何题的历史。每次重新启动评测进程都会重新执行一次。预热日志记录时间、进程、命中数量和返回摘要。

复核时保留阶段目录内的 `priming.jsonl`。脚本会检查首次预热记录是否早于该批次的首个模型请求，拒绝合并带预热日志和不带日志的阶段。预热组的汇总含有 `retrieval_startup=prewarmed`。没有预热日志的历史批次需要按原始运行记录判断启动方式。
