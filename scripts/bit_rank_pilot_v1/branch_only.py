"""Isolate 224 residual projections + additions. No backbone, no task success or policy timing."""
import torch,sys,json,time,os,socket,subprocess,shutil,hashlib
import torch.nn.functional as F
from pathlib import Path
from parent_check import P,sha
def run():
    d=json.load(open('round.json'))
    auth=json.load(open(sys.argv[1]+'.auth'))
    assert socket.gethostname()==d['hostname']==auth['hostname'] and P.name==d['round_id']
    assert auth['config_sha256']==sha(P/'round.json') and auth['source_sha256']==sha(Path(__file__))
    assert d['gpu_uuid']==subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    assert not (P/'STOP_NEW_GPU').exists() and shutil.disk_usage(P).free>12*2**30
    out=P/sys.argv[1];out.mkdir(exist_ok=False)
    a=P/'payload/training/response-svd/steps-1000'
    gate=json.load(open('inputs-gate.json'))
    assert gate['gate']=='PASS_PARENT_INPUTS_ONLY' and sha(a/'adapter.pt')==gate['historical_adapter']
    state=torch.load(a/'adapter.pt',map_location='cpu',weights_only=True)
    meta=json.load(open(a/'artifact.json'))
    assert {k:list(v.shape) for k,v in state.items()}==meta['tensor_shapes'] and len(state)==448
    keys=[k[:-8] for k in state if k.endswith('0.weight')]
    assert len(keys)==224
    torch.manual_seed(7)
    def rnd(m,n):return torch.randn(m,n,dtype=torch.bfloat16,device='cuda')*.01
    r8=[(state[k+'0.weight'].to('cuda',torch.bfloat16),state[k+'1.weight'].to('cuda',torch.bfloat16)) for k in keys]
    test8=[(rnd(8,A.size(1)),rnd(B.size(0),8)) for A,B in r8]
    test16=[(rnd(16,A.size(1)),rnd(B.size(0),16)) for A,B in r8]
    for factors in [r8,test8,test16]:
        assert all(w.isfinite().all() for f in factors for w in f)
    rows=[]
    for tokens in (576,608,640):
        X={k:rnd(tokens,k) for k in (4096,11008)}
        Y={k:rnd(tokens,k) for k in (4096,11008)}
        def call(factors,validate=False):
            for A,B in factors:
                v=Y[B.size(0)]+F.linear(F.linear(X[A.size(1)],A),B)
                if validate:assert torch.isfinite(v).all()
        paths={'archived_r8':r8,'controlled_r8':test8,'controlled_r16':test16}
        for f in paths.values():
            call(f,True)
            for _ in range(50):call(f)
        torch.cuda.synchronize()
        for rep in range(5):
            order=list(paths);j=rep%3
            for name in order[j:]+order[:j]:
                assert not (P/'STOP_NEW_GPU').exists()
                e=[torch.cuda.Event(enable_timing=True) for _ in range(41)]
                for it in range(40):
                    e[it].record()
                    call(paths[name])
                e[-1].record()
                torch.cuda.synchronize()
                rows.append(dict(tokens=tokens,block=rep,kind=name,cuda_ms=[a.elapsed_time(b) for a,b in zip(e,e[1:])]))
    (out/'branch.json').write_text(json.dumps(dict(gate='PASS_224_BRANCH_ONLY',scope='Synthetic activations and reused buffers. 224 sequential BF16 projections + adds, excludes base and hooks. controlled ranks use random weights. No model latency or actions.',adapter=gate['historical_adapter'],rows=rows),allow_nan=False))
if __name__=='__main__':run()