import numpy as np,json,hashlib,collections,pathlib
P=pathlib.Path
g=json.load(open('branch60/gate.json'))
assert g['gate']=='PASS_PAIRED_SINGLE_CHUNK_60' and P('branch60.exit').read_text().strip()=='0'
D={};cases=json.load(open('replay01/cases.json'))
for r in g['rows']:
 k,t=r['key'],r['tag']
 p=P('branch60')/(k+'-'+t)
 assert r==json.load(open(p/'result.json')) and r['prefix_exact'] and (k,t) not in D
 f=p/'suffix.npz'
 assert hashlib.sha256(f.read_bytes()).hexdigest()==r['sha']
 with np.load(f) as x,np.load('replay01/'+t+'/actions.npz') as a:
  assert np.array_equal(x['raw'][0],a[k]) and all(np.isfinite(y).all() for y in x.values())
  assert len(x['states'])==len(x['actions'])==r['steps']-8*r['boundary'] and len(x['raw'])==r['remaining_queries']
  assert r['success'] or r['steps']==220
 D[k,t]=r
assert set(D)=={(k,t) for k,v in cases.items() if v['branch'] for t in 'RH'} and len(D)==120
for t in 'RH':
 print(t,sum(r['success'] for (k,u),r in D.items() if t==u),[k for (k,u),r in D.items() if t==u and not r['success']],sum(r['remaining_queries'] for (k,u),r in D.items() if t==u))
print(collections.Counter((r['success'],D[k,'H']['success']) for (k,t),r in D.items() if t=='R'))
base={(x['original']['task'],x['original']['reset']):x['original'] for x in json.load(open('repL20/gate.json'))['rows'] if x['reconstruction']['exact']}
assert set(base)=={(i,j) for i in range(10) for j in (6,16)}
assert collections.Counter((v['task'],v['reset']) for v in D.values())=={k:6 for k in base}
for (key,tag),v in D.items():
 assert tuple(map(int,key.split('-')))==(v['task'],v['reset'],v['boundary'])
print('L',sum(a['success'] for a in base.values()),sum(base[v['task'],v['reset']]['queries']-v['boundary'] for (_,u),v in D.items() if u=='R'))
import tarfile,re,os,time
from pathlib import Path
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
if not Path('STOP_NEW_GPU').exists():Path('STOP_NEW_GPU').write_text('Completed paired pilot; no new GPU dispatch')
assert not any(p.read_text().strip()!='0' for p in Path('.').glob('*.exit'))
a=Path('closure-v3');a.mkdir(exist_ok=True)
files=[];omitted=[]
for p in sorted(Path('.').rglob('*')):
 if p.parts[0] in ['closure-v3','payload','spatial'] or p.is_symlink() or not p.is_file() or '__pycache__' in p.parts:continue
 row=dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))
 if p.suffix=='.pt' and not (p.name=='adapter.pt' and p.parts[0].startswith('train')):omitted.append(row);continue
 if p.suffix in ['.json','.py','.log','.auth','.plan','.txt']:
  if re.search(rb'gh[pousr]_[a-zA-Z0-9]{28,}|github_pat_[A-Za-z0-9_]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY|Authorization: Bearer [a-zA-Z0-9]{8,}|VLA061_PASSWORD[=][^\x27\x22,\s]{4,}',p.read_bytes()):raise ValueError(str(p))
 files.append(row)
idx=dict(round=Path.cwd().name,files=files,server_only=omitted,external=['spatial','payload','20261230-061-bit-rank-v2 (see parent.json)'],safety_scan='passed')
(a/'index.json').write_text(json.dumps(idx,indent=1))
f=a/'pilot-061-20261231.tar.gz'
with tarfile.open(f,'x:gz',compresslevel=1) as tar:
 for row in files:tar.add(row['path'],recursive=False)
 tar.add(a/'index.json')
with tarfile.open(f,'r:gz') as tar:
 rows={v['path']:v for v in files}
 for m in tar:
  if m.name=='closure-v3/index.json':assert json.load(tar.extractfile(m))==idx;continue
  assert hashlib.sha256(tar.extractfile(m).read()).hexdigest()==rows.pop(m.name)['sha256']
 assert not rows
print(f.stat().st_size,sha(f),len(files),len(omitted),sum(x['bytes'] for x in omitted))
os.sync()
