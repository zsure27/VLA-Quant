from bind_v3 import *
stage=sys.argv[1]
quota=json.loads(sys.argv[2])
if stage=='replay01':
    parent='repL20'
    expected='PASS_L_RECONSTRUCT_20'
    file='replay_v3.py'
    key='replay-source.json'
elif stage=='branch60':
    parent='replay01'
    expected='PASS_MATCHED_NATIVE_REPLAY_80'
    file='branch_v3.py'
    key='branch-source.json'
else:raise ValueError(stage)
gate=parent+'/gate.json'
assert json.load(open(gate))['gate']==expected and Path(parent+'.exit').read_text().strip()=='0'
assert not (P/stage).exists() and not (P/(stage+'.auth')).exists()
data=dict(gate_sha=sha(gate))
if stage=='branch60':data.update(cases_sha=sha(parent+'/cases.json'))
if not Path(key).exists():write(key,data)
assert json.load(open(key))==data
from bind_follow import start
start(stage,file,[],gate,quota)
