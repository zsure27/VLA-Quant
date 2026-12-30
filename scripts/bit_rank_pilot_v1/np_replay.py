"""Matched N/P application and training-input diagnostics. No rollouts, no packed speed claim."""
from pathlib import Path
import os,json,sys,subprocess,time,hashlib
P=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def profiles(bits):
    from qvla.run_eval_official_quant import load_profiles
    from diagnostics.awq_interventions import attention_no_clip_primary_g64_plan,check_peer
    gate=json.load(open(P/'cal01/gate.json'))
    assert gate['gate']=='PASS_RECALIBRATED_AWQ_PROFILES_ONLY' and (P/'cal01.exit').read_text().strip()=='0'
    data=[]
    for row,(b,g) in zip(gate['rows'],[(2,64),(2,128),(4,64)],strict=True):
        d=P/f'cal01/w{b}g{g}'
        f=d/'profile.pt'
        assert (d/'exit').read_text()=='0' and sha(f)==row['sha256'] and row['entries']==422
        e,m=load_profiles([f],'awq')
        assert (m['bits'],m['group_size'],m['activation_bits'],m['seed'])==(b,g,16,7)
        assert m['sample_sha256']==row['samples'] and len(row['samples'])==32
        assert m['checkpoint_identity']['sha256']==json.load(open(P/'inputs-gate.json'))['checkpoint_required']
        data.append((e,m))
    two,vis,four=data
    check_peer(*two,*four)
    scales,targets,_=attention_no_clip_primary_g64_plan(*vis,two)
    assert bits in (2,4)
    if bits==4:
        scales=four[1]['block_scales']
        for n in list(targets):
            if n.startswith('language_model.'):
                e=dict(four[0][n])
                if '.self_attn.' in n:e['clip_max']=None
                targets[n]=(e,4,64)
    assert len(scales)==32 and len(targets)==422
    return scales,targets,two[1]
def apply(bits):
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
        counts[i]+=1
    assert counts==[224,93,105] and not any(p.requires_grad for x in (m,h,pr) for p in x.parameters())
    return args,dict(bits=bits,counts=counts,language=hh[0].hexdigest(),vision=hh[1].hexdigest())
def single(bits,out):
    import torch
    from diagnostics.probe import predict
    t=time.time()
    args,record=apply(bits)
    cache=P/'payload/inputs/inherited-pretraining-cache'
    labels=torch.load(cache/'teacher-targets.pt',map_location='cpu',weights_only=True)
    hashes=json.load(open(cache/'teacher-input-hashes.json'))
    ys={};errs=[]
    with torch.no_grad():
        for name in sorted(labels)+[sorted(labels)[0]]:
            path=P/'payload/inputs/student80'/name
            raw,y,hs=predict(path,*args,state_space='policy_normalized_proprio')
            assert hs==hashes[name] and raw.shape==y.shape==(8,7) and torch.isfinite(y).all() and torch.isfinite(raw).all()
            if name in ys:assert torch.equal(y,ys[name]);continue
            ys[name]=y;errs.append(float((y-labels[name]).square().mean()))
    assert len(ys)==80
    torch.save(ys,out/'actions.pt')
    record.update(n=len(ys),train_mse=sum(errs)/len(errs),seconds=time.time()-t,peak=torch.cuda.max_memory_allocated(),actions_sha256=sha(out/'actions.pt'))
    (out/'result.json').write_text(json.dumps(record,allow_nan=False))
def run(root):
    root.mkdir(exist_ok=False)
    rows=[]
    for bits in (2,4):
        assert not (P/'STOP_NEW_GPU').exists()
        out=root/f'w{bits}';out.mkdir()
        r=subprocess.run([sys.executable,'-u',__file__,str(bits),str(out)],stdout=open(out/'run.log','x'),stderr=subprocess.STDOUT)
        (out/'exit').write_text(str(r.returncode));r.check_returncode()
        rows.append(json.load(open(out/'result.json')))
    assert rows[0]['vision']==rows[1]['vision'] and rows[0]['language']!=rows[1]['language']
    (root/'gate.json').write_text(json.dumps(dict(gate='PASS_NP_TRAIN_OBSERVATIONS_ONLY',rows=rows)))
if __name__=='__main__':
    if len(sys.argv)==3:single(int(sys.argv[1]),Path(sys.argv[2]))
    else:run(Path(sys.argv[1]))
