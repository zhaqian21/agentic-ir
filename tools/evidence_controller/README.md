# SIEVE 的单次补读实验

在 MuSiQue Structured 上固定 LongCat-2.6-Flash-Preview 和 SIEVE-BM25，比较原策略和 `read-once-v1`。每题最多将一次模型动作换成对已展示页面的阅读。**同一批 100 题两组都答对了 21 题。** 2 题改对，2 题改错，未观察到准确率增益。该批轨迹参与过问题诊断，结果用于回测。另有独立抽取的 6 道开发题，两批分开报告。

## 结果

| 样本和策略 | 精确匹配 | 答案 F1 | 文档召回率@10 | 模型调用 | 输入加输出 | 未命中输入加输出 |
|---|---:|---:|---:|---:|---:|---:|
| 开发 6 题，原策略 | 2/6 | 50.00% | 56.94% | 61 | 564,075 | 84,896 |
| 开发 6 题，补读 | 2/6 | 52.38% | 56.94% | 79 | 826,789 | 69,108 |
| 回测 100 题，原策略 | 21/100 | 30.78% | 57.42% | 1,244 | 13,469,827 | 1,124,320 |
| 回测 100 题，补读 | 21/100 | 30.81% | 55.25% | 1,289 | 15,986,255 | 1,110,297 |

上表按每组完整轨迹汇总，输入包含历史记录。前 10 篇按首次展示顺序去重，计算标注支撑文档的召回比例，再对各题取平均。第 48、74 题由错转对，第 15、37 题由对转错。配对的双侧精确 McNemar 检验 p = 1。两组在 2、3、4 跳上的正确题数分别为 13/34、4/33、4/33 和 12/34、5/33、4/33。

- **配对方式**。开发抽取 2、3、4 跳各 2 道。回测沿用[三种检索器的完整配对样本](https://github.com/zhaqian21/agentic-ir/pull/2)，其中包含按原顺序补齐的两道 3 跳题。评分前保留所有回测题。复用原策略的真实模型输出直到首次改变动作。此后将实际执行的阅读及返回交给模型继续作答。未干预的 53 道题直接保留原答案，另 47 道题有新的模型续答，两组在这 47 道中各答对 8 道。
- **用量**。开发两组共享 50 次调用，合计新增 90 次、105,427 净 token。回测复用 608 次，新增 681 次、738,982 净 token。100 题补读组完整净用量含已复用的 371,315。原始总量增加 18.68%，输入缓存命中比例从 92.10% 变为 93.53%。净用量低 1.25% 不能证明稳定节省。
- **阅读效果**。所有 47 次实际替换均从搜索改为读取。41 次返回非空，其中 14 次读到标注支撑文档的内容，9 次是本题首次成功打开该文档。6 次返回空正文。标注只在评分和事后核对时使用，文档命中无法说明章节是否提供了所缺的事实。
- **复核范围**。本地用同一 Lucene 索引重放开发两组的 126 次和回测干预轨迹的 888 次工具操作，返回及排序均一致。原始 100 题中两次 BM25 首轮返回与后续预热重放存在差别，均未触发本次干预，保留历史记录。

## 复算汇总

从仓库根目录执行，使用 Python 3.11 标准库。命令只读已发布的表格，测试用合成数据演示控制器决策。

```sh
python -m unittest discover -s tools/evidence_controller -v
python tools/evidence_controller/report/results.py --sample dev6
python tools/evidence_controller/report/results.py --sample backtest100
```

[开发题](dev6.csv)和[回测题](backtest100.csv)每题两行。`num` 为组内题序，`instance` 为公开样本 ID，`change_at` 为首次改动的模型调用序号，0 表示沿用全部步骤。`shared_calls` 包含提出被替换动作的那次调用。`net = prompt - cached + output`。`actual_net` 只计本轮新增用量，历史基线该列为 0。[阅读检查](read-audit.csv)每次干预一行，仅在报告中按样本、题序和调用位置关联。`opened_before` 表示此前已读到同页的非空正文。

## 接入方式

使用固定的 [SkimSearchAgent 4794575](https://github.com/ielab/skim-search-agent/tree/4794575e5de52251e97b3dd6bb1482f3b142a960)，BM25 的 `agent_research_snip` 和 `loop` 驱动，最多 100 步。两组提示摘要均为 `173e8a4dde7fd63c`。请求设温度 0.7、top_p 0.95，关闭思考，单次输出上限 4,000 token。未指定服务端随机种子，重新生成可能不同。原论文的 Tongyi 验证另行记录。

在上游循环接收每题的策略时包装一次，向 `record` 传入独立的日志回调，参数为调用次序、解析后的原提议、决策、原始输出和实际执行文本。

```python
from agent_search.agent.actions import parse_tool_call
from agent_search.agent.call_formats import parse_alternate
from tools.evidence_controller.adapter import ReadOnce

def for_question(policy, record):
    return ReadOnce(
        policy,
        lambda raw: parse_tool_call(raw) or parse_alternate(raw),
        record,
        tag="s",
        mode="apply",
        max_steps=100,
    )
```

`off` 直接返回原提议。`observe` 记录候选并保留原动作。`apply` 每题至多替换一次，之后继续用原策略。控制器只看问题、模型拟执行动作和此前已展示的结果。它在最近一次搜索前五项中选择目录章节、信息框或导言。候选分由标题匹配、关系提示、内容新颖性、排名倒数与长度成本组成，权重依次为 0.35、0.35、0.20、0.10 和 −0.10。候选须达到 0.65 且比当前动作评分高至少 0.15。该规则是待检验的启发式，尚未学习每个动作能带来的真实证据增益。
