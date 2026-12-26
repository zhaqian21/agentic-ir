from audit import *
import hashlib
root=d.parents[1]
with (root/'support.jsonl').open('rb') as stream:
 assert hashlib.file_digest(stream,'sha256').hexdigest()==next(f['lfs']['sha256'] for f in json.loads((root/'support-meta.json').read_text())['siblings'] if f['rfilename']=='musique_ans_v1.0_dev.jsonl')
def norm(s):return ' '.join(s.casefold().split())
bydoc=collections.defaultdict(list)
seen=set()
with (root/'support.jsonl').open(encoding='utf8') as f:
 for line in f:
  r=json.loads(line)
  q=r['id']
  if q not in qs or norm(r['question'])!=norm(qs[q]['text']):continue
  seen.add(q)
  for p in r['paragraphs']:
   if p['is_supporting']:
    for k in gold[q]:bydoc[k].append((q,p))
titles=set()
matches=collections.defaultdict(list)
expected=set()
for doc in rows('corpus.jsonl'):
 k=doc['_id']
 for q,p in bydoc[k]:
  key=(q,p['idx'])
  expected.add(key)
  if norm(p['title'])!=norm(doc['title']):continue
  titles.add(key)
  for i,s in enumerate(doc['sections']):
   if norm(p['paragraph_text']) and norm(p['paragraph_text']) in norm(s['text']):
    matches[key].append((k,i,s['heading']))
unique={key:v[0] for key,v in matches.items() if len(v)==1}
print('same ID + question',len(seen),'support passages',len(expected),'title matched',len(titles),'contained',len(matches),'unique',len(unique),'all unique questions',len(seen-{q for q,i in expected-unique.keys()}))
with (root/'section_candidates.jsonl').open('x',encoding='utf8') as f:
 for (q,i),(k,n,h) in sorted(unique.items()):
  print(json.dumps(dict(qid=q,paragraph_idx=i,doc=k,section_index_zero_based=n,heading=h)),file=f)
