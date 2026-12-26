import json,csv,collections
from pathlib import Path
d=Path(__file__).resolve().parent/'data/musique_structured'
def rows(name):
 with (d/name).open(encoding='utf8') as f:
  for line in f: yield json.loads(line)
qs={q['_id']:q for q in rows('queries.jsonl')}
docs={}
for doc in rows('corpus.jsonl'):
 assert doc['_id'] not in docs
 docs[doc['_id']]=len(doc['sections'])
gold=collections.defaultdict(set)
with (d/'qrels/test.tsv').open(encoding='utf8') as f:
 for r in csv.DictReader(f,delimiter='\t'):
  if int(r['score'])>0: gold[r['query-id']].add(r['corpus-id'])
pairs=[(q,k) for q in gold for k in gold[q]]
missing=sum(k not in docs for q,k in pairs)
print('fields',list(doc),list(doc['sections'][0]),list(next(iter(qs.values()))),list(r))
print('docs',len(docs),'multi_section',sum(n>1 for n in docs.values()),'questions',len(qs),'answers',sum(bool(q.get('answer')) for q in qs.values()),'positive_pairs',len(pairs),'missing_docs',missing,'unmatched_questions',len(qs.keys()^gold.keys()))
print('gold section counts',collections.Counter(docs.get(k) for q,k in pairs).most_common(10))
assert len(qs)==2409 and qs.keys()==gold.keys() and not missing
