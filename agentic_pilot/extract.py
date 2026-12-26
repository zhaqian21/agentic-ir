import json, re, urllib.request, concurrent.futures
from pathlib import Path
root=Path(__file__).resolve().parent
base='https://huggingface.co/datasets/liuqi6777/bcp_search_agent_trajectory/resolve/af778a3994cfcb30a8a9ab5abcbcb7c7fcbf645f/'
def extract(model):
    rows=[]
    with urllib.request.urlopen(base+model+'/predictions.jsonl',timeout=90) as r:
        for line in r:
            x=json.loads(line)
            events=[]
            t=0
            for m in x['messages']:
                if m['role']=='assistant': t+=1
                if m['role']!='tool':continue
                s=m['content']
                ds=re.findall(r'(?m)^[1-5]\. Document ID: (\d+)',s)
                v=re.match(r'Successfully visited the docid (\d+)',s)
                if v:events.append([t,'v',v[1]])
                elif ds:events.append([t,'s',ds])
                else:events.append([t,'other',None])
            rows.append([x['termination'],events])
    (root/(model+'.json')).write_text(json.dumps(rows))
    print(model,len(rows),flush=True)
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(pool.map(extract,['qwen35-35b-a3b','glm51']))
