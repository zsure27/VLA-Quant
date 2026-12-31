from bind_v3 import *
O=P.parent/'20261230-061-bit-rank-v2'
assert sha(O/'round.json')=='331484b2eadebe2f89ba8d9e408f109acc27bf8c2d36b28cf2f7c3e4204d7063'
gpu=cmd("nvidia-smi","--query-gpu=uuid","--format=csv,noheader")
assert gpu=='GPU-e82e143d-7938-5a2f-aea4-56c7f962e5e3'
d=json.load(open(O/'round.json'))
d.update(round_id=P.name,parent=O.name,dev=[6,16],gpu_uuid=gpu,heartbeat='ccfcc269-f6e7-4daf-8b23-96babbf5ca22',primary_at_registration={"usedPercent":13,"windowDurationMins":300,"resetsAt":1798715814,"time":1798697938},stage0='Independent Spatial L reconstruction all tasks resets 6,16 only',stage1='Matched replay and single chunk paired interventions conditional on exact restoration',stage2='No selector or reserved reset evaluation')
write('round.json',d)
sys.path.insert(0,str(O))
from parent_check import check
from qvla.baseline_contract import checkpoint_identity
assert check()==json.load(open(O/'inputs-gate.json'))
ck=checkpoint_identity(P/'spatial')['sha256']
assert ck=='b909ec7ebc9d41890a7b956118763af4a78e408ba7a39106d2be4b3109918340'
idx=json.load(open(O/'closure-v2/index.json'))
match={}
for r in idx['files']+idx['server_only']:
 p=r['path']
 if p.endswith(('.py','/profile.pt','/gate.json','/adapter.pt','.exit')):
  assert sha(O/p)==r['sha256'],p
  match[p]=r['sha256']
assert json.load(open(O/'branch60/gate.json'))['gate']=='PASS_PAIRED_SINGLE_CHUNK_60'
write('parent.json',dict(gate='PASS_V3_PARENT',sources=match,checkpoint=ck,round_sha=sha('round.json')))
print(len(match),sha('round.json'),sha('parent.json'))