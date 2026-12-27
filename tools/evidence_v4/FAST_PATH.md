# 单独测试 Lucene 的候选解释开销

排序缓存只对命中重复表达式的请求生效。检查前 50 道开发题时，精确分支只命中 1 次。阅读固定的上游实现后，发现可独立移除一项与问题、答案和搜索方向都无关的计算。保留已冻结的 V4 及其全部对照，新增可选的 `scores_only`，不改变原策略、V3 和 V4 的动作规则。

- [上游引擎](https://github.com/ielab/skim-search-agent/blob/4794575e5de52251e97b3dd6bb1482f3b142a960/agent_search/retrievers/lucene/engine.py#L249-L272)在返回候选时调用 Lucene 的 explain，尝试提取命中字段。回退检索的候选池默认至少 100 条。
- [纯 BM25 适配器](https://github.com/ielab/skim-search-agent/blob/4794575e5de52251e97b3dd6bb1482f3b142a960/agent_search/retrievers/lucene/adapters.py#L205-L249)取出文档编号和分数，单独获得命中总数。[SIEVE 的展示层](https://github.com/ielab/skim-search-agent/blob/4794575e5de52251e97b3dd6bb1482f3b142a960/agent_search/tools/search_bql/tool.py#L216-L260)用候选内容及查询词重新生成 matched 字段。
- 仅在上述固定的纯 BM25 适配器内部关闭多余的候选解释。维持原始搜索、过滤、打分、候选池大小、排序、命中总数、摘要和最终字段计算。共享索引与上游源码保持原样。更换上游或工具实现后需重验。

## 追加验证

在单独计时前提交本文件及代码。使用同一组 100 条完整 V3 历史动作、原索引和原 k。比较相同动作下的原 V3 和完整 V4 加可选加速。每题用两种顺序各一次，分别统计搜索及章节读取调用耗时，保留异常和与历史记录的差异。逐题逐步比对工具文本、文档顺序及最终排名。只要加速引入差异就不建议启用。耗时仅指本地工具，不外推成模型端加速比例。
