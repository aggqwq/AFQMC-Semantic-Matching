import hashlib,requests,json,os
from pathlib import Path
out=Path('weights/macbert')
repo='hfl/chinese-macbert-base'
api='https://hf-mirror.com/'
m=requests.get(api+'api/models/'+repo+'?blobs=true',timeout=20).json()
assert m['sha']=='a986e004d2a7f2a1c2f5a3edef4e20604a974ed1'
hashes={}
for f in m['siblings']:
 n=f['rfilename']
 if n not in ('config.json','pytorch_model.bin','tokenizer.json','tokenizer_config.json','vocab.txt','special_tokens_map.json','added_tokens.json'): continue
 path=out/n
 if not path.exists():
  if n.endswith('.bin'):
   p=out/(n+'.part')
   if not p.exists():
    import subprocess
    subprocess.run(['curl','-fsSL','--retry','3','-o',str(p),'https://www.modelscope.cn/models/'+repo+'/resolve/master/'+n],check=True)
   assert hashlib.sha256(p.read_bytes()).hexdigest()==f['lfs']['sha256']
   p.replace(path)
  else:
   r=requests.get(api+repo+'/resolve/'+m['sha']+'/'+n,timeout=35)
   r.raise_for_status()
   path.write_bytes(r.content)
 b=path.read_bytes()
 if 'lfs' in f:assert hashlib.sha256(b).hexdigest()==f['lfs']['sha256']
 else:assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==f['blobId']
 hashes[n]=hashlib.sha256(b).hexdigest()
 print(n,'OK')
(out/'source.json').write_text(json.dumps(dict(repo=repo,revision=m['sha'],sha256=hashes),indent=2))
