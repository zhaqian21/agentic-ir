from pathlib import Path
from collections import defaultdict, Counter
import json
import random
from statistics import mean
base=Path(__file__).resolve().parent
judgments=defaultdict(set)
for line in (base/'evidence.txt').read_text().splitlines():
    q,_,d,rel=line.split()
    if int(rel)>0:judgments[q].add(d)

for f in sorted(base.glob('*.json')):
    records=json.loads(f.read_text())
    assert len(records)==len(judgments)==830
    totals=Counter()
    groups=defaultdict(Counter)
    matches=Counter()
    pools=defaultdict(Counter)
    diffs=[]
    for idx,((status,events),gold) in enumerate(zip(records,judgments.values())):
        search=defaultdict(list)
        visit={}
        st=set()
        for t,typ,arg in events:
            totals[typ]+=1
            if typ=='v':visit.setdefault(arg,t)
            if typ=='s':
                st.add(t)
                totals['slots']+=len(arg)
                for rank,d in enumerate(arg,1):search[d].append((t,rank))
        totals['first_visits']+=len(visit)
        totals['docs']+=len(search)
        totals['search_turns']+=len(st)
        totals['any_match']+=bool(gold.intersection(search))
        totals['incomplete']+=status!='answer'
        local=[]
        for t,typ,ds in events:
            if typ!='s':continue
            fresh=[d for d in ds if visit.get(d,10**6)>t]
            chosen=[d for d in fresh if visit.get(d)==t+1]
            if not chosen:continue
            neg=[d for d in fresh if d not in chosen]
            old=[int(d in gold) for d in neg if search[d][0][0]<t]
            new=[int(d in gold) for d in neg if search[d][0][0]==t]
            if old and new: local.append(mean(old)-mean(new))
            for d in fresh:
                k='selected' if d in chosen else 'later' if d in visit else 'never'
                for sub in ['all', 'reseen' if search[d][0][0]<t else 'fresh']:
                    b=pools[sub]
                    b[k]+=1
                    b[k+'_evidence']+=int(d in gold)
                    if k!='selected':
                        b['negative']+=1
                        b['neg_evidence']+=int(d in gold)
        if local:diffs.append(mean(local))
        for d,occ in search.items():
            turns=sorted(set(t for t,_ in occ))
            v=visit.get(d)
            totals['repeat_turn_slots']+=sum(t>turns[0] for t,_ in occ)
            prior=[t for t in turns if v and t<v]
            if not prior:
                group='no_prior_visit' if v else 'never_open'
            else:
                delayed=any(prior[0]<t<v for t in st)
                group='repeat' if len(prior)>1 else 'delay' if delayed else 'early'
                totals['rank1_initial']+=occ[0][1]==1
                totals['late_turn']+=v>prior[0]+1
            g=groups[group]
            g['count']+=1
            g['evidence']+=int(d in gold)
            g['complete']+=status=='answer'
            g['early_rank1']+=occ[0][1]==1
            if group=='repeat':
                g['later_better_rank']+=min(r for t,r in occ if prior[0]<t<v)<min(r for t,r in occ if t==prior[0])
        for offs in [-1,0,1]:
            matches[offs]+=len(set(search)&list(judgments.values())[(idx+offs)%len(records)])
    print(f.name,totals, 'alignment audit',matches)
    rng=random.Random(42)
    bs=sorted(sum(rng.choices(diffs,k=len(diffs)))/len(diffs) for _ in range(10000))
    print('paired within result lists, equal question weights, n, pp, bootstrap CI:',len(diffs),*[round(100*x,2) for x in (mean(diffs),bs[249],bs[9749])])
    for tag,b in pools.items():
        print(tag,b, 'evidence %',round(100*b['neg_evidence']/b['negative'],2), 'later %',round(100*b['later']/b['negative'],2))
    for group,g in sorted(groups.items()):
        print(group,g, round(100*g['evidence']/g['count'],2))
