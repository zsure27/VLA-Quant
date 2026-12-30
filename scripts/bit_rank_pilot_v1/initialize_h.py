"""Fresh scaled BF16 response initialization, RAM-only activation cache."""
from np_replay import *
import torch
from diagnostics.probe import Recorder,predict
from diagnostics.low_rank_recovery import attach_residual
t=time.time()
out=Path(sys.argv[1]);out.mkdir()
g=json.load(open(P/'np01/gate.json'))
assert g['gate']=='PASS_NP_TRAIN_OBSERVATIONS_ONLY' and (P/'np01.exit').read_text().strip()=='0'
assert sha(P/'np_replay.py')=='275167680deb6b9f247153143fb2544edc82f8b4de9246cb32b29eea90894b31'
paths=sorted((P/'payload/inputs/calibration80').glob('sample-*.npz'))
assert len(paths)==80 and int(Path('/sys/fs/cgroup/memory.current').read_text())<100*2**30
initial={};stats={}
def capture(args,modules,targets):
    rec=Recorder(args[1],capture_traces=False)
    handles=[]
    def hook(n):
        def read(mod,inp):
            x=inp[0].detach()
            j=rec.action_start
            assert rec.action_count==56 and j is not None and x.shape[0]==1 and x.dtype==torch.bfloat16 and len(rows[n])==i
            y=x[0,j:j+56].contiguous().cpu()
            assert y.shape==(56,mod.in_features) and torch.isfinite(y).all()
            rows[n].append(y)
        return read
    for n in sorted(targets):
        if n.startswith('language_model.'):
            rows[n]=[]
            handles.append(modules[n].register_forward_pre_hook(hook(n)))
    try:
        for i,path in enumerate(paths):
            rec.reset(None)
            predict(path,*args)
    finally:
        for h in handles:h.remove()
        rec.close()
    assert len(rows)==224 and all(len(r)==80 for r in rows.values())
def factor(n,mod,w):
    seed=int(hashlib.sha256(n.encode()).hexdigest()[:8],16)
    stats[n]=attach_residual(mod,w,8,seed,input_rows=torch.cat(rows.pop(n)).float(),init='response-svd')
    for j in range(2):
        a=mod.awq_recovery_lora[j].weight.detach().cpu().clone()
        assert torch.isfinite(a).all() and a.count_nonzero()
        initial[f'{n}.awq_recovery_lora.{j}.weight']=a
rows={}

def initialize(bits):
    import torch,inspect
    from diagnostics.probe import initialize_readonly
    from qvla.official_quant_adapter import load_official_functions,validate_targets,apply_awq_entry
    from qvla.awq_block import apply_llama_entry,apply_block_scales
    scales,targets,meta=profiles(bits)
    official=load_official_functions(Path(os.environ['R'])/'sources/official-quantization-pinned-v2')
    args=initialize_readonly(str(P/'spatial'),7)
    cfg,m,h,pr,proc=args
    assert sha(Path(inspect.getsourcefile(type(m))))==meta['model_source_sha256']
    assert m.language_model.config._attn_implementation==meta['llm_attention']=='sdpa'
    torch.backends.cuda.matmul.allow_tf32=False
    validate_targets(m,list(targets))
    modules=dict(m.named_modules())
    for n,s in scales.items():apply_block_scales(modules[n],s,official)
    capture(args,modules,targets)
    counts=[0,0,0];hh=[hashlib.sha256(),hashlib.sha256()]
    for n,(e,b,g) in sorted(targets.items()):
        i=0 if n.startswith('language_model.') else 1 if n.startswith('vision_backbone.featurizer.') else 2
        assert (b,g)==[(bits,64),(2,64),(2,128)][i]
        if i==0:assert (e.get('clip_max') is None)==('.self_attn.' in n)
        mod=modules[n];w=mod.weight.detach().clone()
        (apply_llama_entry if i==0 else apply_awq_entry)(mod,e,official,b,g)
        v=mod.weight.detach()
        assert torch.isfinite(v).all() and not torch.equal(w,v)
        if i==0:
            z=v.reshape(-1,g)[:128].sort().values
            levels=(z[:,1:]!=z[:,:-1]).sum(1).max().item()+1
            assert levels<=2**b and (bits!=4 or levels>4)
        hh[int(i!=0)].update(v.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        if i==0:factor(n,mod,w)
        counts[i]+=1
    assert counts==[224,93,105]
    return args,dict(bits=bits,counts=counts,language=hh[0].hexdigest(),vision=hh[1].hexdigest())

prior=json.load(open(P/'trainR01/gate.json'))
assert prior['gate']=='PASS_R_TRAIN1000' and (P/'trainR01.exit').read_text().strip()=='0'
assert sha(P/'trainR01/adapter.pt')==prior['adapter']
assert [sha(x) for x in paths]==json.load(open(P/'init01/gate.json'))['samples']
args,record=initialize(4)
assert all(record[k]==g['rows'][1][k] for k in record)
assert len(initial)==448 and sum(x.numel() for x in initial.values())==19988480
f=out/'initial-adapter.pt'
torch.save(initial,f)
saved=torch.load(f,map_location='cpu',weights_only=True)
assert saved.keys()==initial.keys() and all(torch.equal(x,saved[k]) for k,x in initial.items())
(out/'layers.json').write_text(json.dumps(stats,allow_nan=False))
record.update(gate='PASS_H_R8_INIT_ONLY',rank=8,seconds=time.time()-t,peak=torch.cuda.max_memory_allocated(),sha256=sha(f),samples=[sha(p) for p in paths])
(out/'gate.json').write_text(json.dumps(record))
