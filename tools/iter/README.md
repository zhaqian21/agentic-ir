# ITER 全库数据与索引

目标为 [ielab/ITER 的 i7 设置](https://github.com/ielab/ITER/tree/afc81c54b51fc4748a4c371a16daa3458d34d0dc)，使用作者发布的 [ITER-Qwen3-Embedding-0.6B](https://huggingface.co/ielabgroup/ITER-Qwen3-Embedding-0.6B)。直接评测已发布的权重，略过采集训练轨迹和再训练。

题目决定要查什么，文档库决定能查到什么。建库时给每个检索单元编码，保存向量和文档编号。搜索时只对当前查询和相关历史编码，通过编号取回原文。固定语料版本、切分、编码器权重和文档编码方式后，这份索引能用于不同题目、答题模型和停止策略。

| 评测集 | 全集 | 固定抽样 | 需编码的完整语料 | [作者指定的索引](https://github.com/ielab/ITER/blob/afc81c54b51fc4748a4c371a16daa3458d34d0dc/docs/index_construction.md) |
|---|---:|---:|---|---|
| BrowseComp-Plus | 830 | 73 | [100,195 篇网页](https://huggingface.co/datasets/Tevatron/browsecomp-plus-corpus) | 单个向量文件，精确搜索 |
| InfoSeek-Eval | 300 | 27 | [11,215,099 个维基片段](https://huggingface.co/datasets/Lk123/wiki-25-512) | FAISS HNSW32 加文档编号表 |

只做第一行可独立开始。更换为 4B 检索器时应重新编码对应的库。向量维度相同也不能证明基础版 Qwen3-Embedding 的索引与 ITER 兼容。

### 现成索引的适用范围

[作者发布页](https://huggingface.co/collections/ielabgroup/iter)列出模型、轨迹和训练数据。[Tevatron 的网页向量](https://huggingface.co/datasets/Tevatron/browsecomp-plus-indexes/tree/main/qwen3-embedding-0.6b)对应通用 Qwen3-Embedding。[其编码示例](https://github.com/texttron/tevatron/tree/main/examples/BrowseComp-Plus)按 4,096 个 token 截断，ITER 的建库设置为 512。示例不能证明预建文件的具体参数。复用任何预建索引前，都要核对模型版本、语料、切分、截断、池化、归一化和编号表。

[论文表 1](https://arxiv.org/html/2608.27912v2#S5.T1)将只用当前搜索词的通用 0.6B 模型列为 Base 对照。默认 ITER 还利用原问题、先前的搜索和本轮推理。两者会改变检索结果及后续行动，测量调用次数或 token 用量时需分开统计。

## 本地准备

从本仓库根目录运行，使用 Python 3.11、curl 和 DuckDB。默认存放至 Git 忽略的 `repro479/iter100`。两个脚本均接受 `--root` 指定其他位置。先检查[固定版本与文件摘要](sources.json)及现有文件。以下命令不会请求答题模型。

```sh
python -m pip install duckdb==2.0.1
python -m unittest discover -s tools/iter -v
python tools/iter/fetch.py --fetch --groups infoseek bcp-questions qrels
python tools/iter/prepare.py questions
python tools/iter/fetch.py --fetch --groups bcp encoder
python tools/iter/prepare.py bcp
python tools/iter/fetch.py --fetch --groups wiki
python tools/iter/prepare.py wiki
```

- `fetch.py` 只在指定 `--fetch` 时下载缺少的文件，可从同名 `.part` 续传。已有文件按大小和 SHA-256 或 Git blob ID 检查，校验失败时停止。可用 `python tools/iter/fetch.py` 离线核对所有输入。
- `prepare.py` 输出至 `ready/`，每套语料保留原编号和完整正文，统一为 `docid` 和 `text`。核对 Wiki 连续编号、网页编号唯一性及两份相关性标注的文档覆盖后写出数量、大小与 SHA-256。再次运行会校验已有导出和记录。
- `ready/datasets/` 含全量问题和文档相关性标注。[InfoSeek](https://huggingface.co/datasets/Lk123/InfoSeek) 的评测文件没有题号，按固定文件行序从 1 编号。网页题取自 [MTEB 的公开查询](https://huggingface.co/datasets/mteb/BrowseCompPlusRetrieval)，核对其 830 个题号与[基准仓库](https://github.com/texttron/BrowseComp-Plus/tree/046949032b0328319cc9a02663a759ec601d9402/topics-qrels)两份标注一致。文档标注共 5,064 对证据关系和 2,407 对金标准关系。题号核验只证明覆盖范围。
- `ready/pilot/` 只放题号和问题。按各组题量比例分配 100 题，在组内按 `SHA256("42/" + 组名 + "/" + 题号)` 升序选取，组名为 `bcp`、`infoseek`。题号及文件摘要记录在 `sample.json`。全集和抽样使用相同的全库文件。
- `ready/data/` 保存 `browse-comp-plus-corpus.jsonl` 和 `corpus.jsonl`，分别对应网页和维基片段。原始资料、题目、权重、向量与轨迹仅在本地保存。

## 建索引前估算

单卡先处理网页，再测维基第一个正式分片，保留产物。两者正文长度分布不同，要分别记录读取、分词、编码和保存的总用时。维基图构建还受 CPU 和内存带宽影响。

| 阶段 | 耗时估算公式 | 假设吞吐量 | 对应时间 |
|---|---|---:|---:|
| 网页编码 | 100,195 ÷ 每秒网页数 | 50–100 | 17–34 分钟 |
| 维基编码 | 11,215,099 ÷ 每秒片段数 | 50–100 | 31–62 小时 |
| 维基建图 | 11,215,099 ÷ 每秒插入数 | 500–1,500 | 2–6 小时 |

以上为规划示例，顺序执行合计约 34–70 小时，未在特定显卡上测量。下载、环境安装、验收和问答另计。首个分片可更新编码预估，建图速率可能随图增大而下降。

作者的编码脚本把 1,024 维向量转为 float32 后保存。网页向量约 0.41 GB，维基向量约 45.94 GB。按 [FAISS 的存储公式](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)粗估，维基图连向量约 49 GB。构建要同时保留分片、图、原文件、导出文件和数据缓存。检索程序还会把正文读入内存。规划时建议维基任务使用至少 128 GiB 主机内存和 300 GB 可用 SSD，按实际峰值调整。

## 建库步骤

以下是未来在已配好 [ITER 环境](https://github.com/ielab/ITER/tree/afc81c54b51fc4748a4c371a16daa3458d34d0dc)的 Linux 机器上执行的 Bash 命令。先核实硬件和预算。使用作者仓库内的 Tevatron，默认 FlashAttention 2。按[原始参数](https://github.com/ielab/ITER/blob/afc81c54b51fc4748a4c371a16daa3458d34d0dc/src/config.py)编码，批大小 32 和维基分成 128 份是本方案的运行选择。每个编码进程仅暴露一块显卡。

下文假定已把核验过的 `encoder/` 和 `ready/` 放到 `$ROOT`，作者代码放到 `$ROOT/upstream`。每种索引使用独立目录。若已经有匹配的完整索引，可直接进入验收。代码块在同一个 Bash 会话内使用。

```bash
set -euo pipefail
ROOT=/path/to/iter100
cd "$ROOT/upstream"
ENC="$ROOT/encoder"
BCP="$ROOT/indexes/i7_bcp"
WIKI="$ROOT/indexes/i7_wiki"
mkdir -p "$BCP" "$WIKI"
encode_shard() {
  local corpus="$1" out="$2" shards="$3" i="$4"
  test ! -e "$out" && test ! -e "$out.partial" || return 1
  CUDA_VISIBLE_DEVICES=0 python -m tevatron.retriever.driver.encode \
    --model_name_or_path "$ENC" --dataset_path "$corpus" \
    --encode_output_path "$out.partial" --output_dir "$ROOT/encode-logs" \
    --dataset_number_of_shards "$shards" --dataset_shard_index "$i" \
    --passage_max_len 512 --normalize --pooling eos --passage_prefix "" \
    --per_device_eval_batch_size 32 --padding_side left --fp16
  mv "$out.partial" "$out"
  sha256sum "$out" > "$out.sha256"
}
```

### 网页库

```bash
encode_shard "$ROOT/ready/data/browse-comp-plus-corpus.jsonl" "$BCP/index-000.pkl" 1 0
python src/index_meta.py --index-dir "$BCP" --retriever "$ENC"
```

### 维基片段库

先跑第 0 片，测量后再安排其余分片。已完成的分片必须来自同一语料、权重和分片配置。位置与编号映射要保留。下例顺序执行。

```bash
encode_shard "$ROOT/ready/data/corpus.jsonl" "$WIKI/index-000.pkl" 128 0
```

```bash
for ((i=0; i<128; i++)); do
  printf -v out '%s/index-%03d.pkl' "$WIKI" "$i"
  if [[ ! -e "$out" ]]; then
    encode_shard "$ROOT/ready/data/corpus.jsonl" "$out" 128 "$i"
  fi
  sha256sum -c "$out.sha256"
done
```

分片通过下述检查后调用作者的 CPU 建图程序。建图脚本会写入编码器信息。

```bash
parts=("$WIKI"/index-*.pkl)
test "${#parts[@]}" -eq 128
test ! -e "$WIKI/index.faiss"
test ! -e "$WIKI/index.lookup.pkl"
python src/build_ann_index.py --shards "$WIKI/index-*.pkl" --out-dir "$WIKI" \
  --index-type HNSW32 --ef-construction 200 --ef-search 256 --retriever "$ENC"
```

## 验收和试验边界

1. 仅加载可信来源的向量文件。逐片核实向量与编号一一对应，维度 1,024，数值有限，向量长度约为 1。编号全集应与对应语料一致，没有缺失或重复。检查维基图的总数及编号表与分片顺序一致。保存语料、编码器、分片、最终索引的版本和摘要。
2. 在独立的上游运行目录挂载 `ready/data` 和 `ready/datasets` 到同名相对路径，保留原始文件。确保 `encoder.json` 记录了实际编码器、512、eos 和归一化设置。下面两条命令只检查参数并显示客户端命令。它们不会验证索引内容。
3. 实跑 100 题时，使用打印出的客户端参数，将 `--query` 分别指向 `ready/pilot/bcp.tsv` 与 `ready/pilot/infoseek.tsv`。保留上游环境设置 `MAX_LLM_CALL_PER_RUN=50`、`LRAT_STRONG_PROMPT=1`，每次搜索 10 项，每条摘要最多 64 token，保持默认不去重。分别保存轨迹和每次请求的输入、缓存命中、输出量。按请求汇总未命中输入与输出，单列重试。
4. [原始评测](https://github.com/ielab/ITER/blob/afc81c54b51fc4748a4c371a16daa3458d34d0dc/docs/evaluate.md)使用论文指定答题模型。替换为 LongCat 需另配客户端，结果单独报告。InfoSeek 评分使用完整三列答案表。网页题若要报告答题成功率，另需官方答案文件和评判模型，文档标注仅支持检索核验。

```bash
python run_eval.py --setting i7 --backbone tongyi --benchmark bcp \
  --retriever "$ENC" --index "$BCP/index-000.pkl" --dry-run
python run_eval.py --setting i7 --backbone tongyi --benchmark infoseek \
  --retriever "$ENC" --index "$WIKI/index.faiss" --dry-run
```
