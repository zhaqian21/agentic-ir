from pathlib import Path
import json,hashlib,subprocess,sys
root=Path(__file__).resolve().parent
meta=json.loads((root/'hf.json').read_text(encoding='utf-8-sig'))
base=sys.argv[1] if len(sys.argv)>1 else 'https://huggingface.co'
for key in ['queries.jsonl','qrels/test.tsv','corpus.jsonl']:
 f=next(x for x in meta['siblings'] if x['rfilename']=='structured/'+key)
 p=root/'data'/'musique_structured'/key
 p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_suffix('.part')
 if not p.exists():
  url=f"{base}/datasets/wshuai190/musique-structured/resolve/{meta['sha']}/structured/{key}"
  subprocess.run(['curl.exe','-q','-fsSL','--proto','=https','--connect-timeout','20','--max-time','600','--retry','2','-C','-','-o',str(tmp),url],check=True)
 source=p if p.exists() else tmp
 assert source.stat().st_size==f['size']
 if 'lfs' in f:
  with source.open('rb') as stream: assert hashlib.file_digest(stream,'sha256').hexdigest()==f['lfs']['sha256']
 else:
  assert hashlib.sha1(f"blob {f['size']}\0".encode()+source.read_bytes()).hexdigest()==f['blobId']
 if source==tmp: tmp.rename(p)
 print(key,f['size'],'verified',flush=True)
