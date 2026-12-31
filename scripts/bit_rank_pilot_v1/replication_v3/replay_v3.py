"""Matched native action replay. Raw policy commands, not end effector displacements."""
from replicate import C
from dev_l import *
from diagnostics.probe import initialize_readonly
def cases():
    assert sha(C/'repL20/gate.json')==json.load(open(C/'replay-source.json'))['gate_sha']
    gate=json.load(open(C/'repL20/gate.json'))
    assert gate['gate']=='PASS_L_RECONSTRUCT_20' and (C/'repL20.exit').read_text().strip()=='0'
    assert len(gate['rows'])==20 and {(v['original']['task'],v['original']['reset']) for v in gate['rows']}=={(t,r) for t in range(10) for r in (6,16)}
    result={}
    for v in gate['rows']:
        a=v['original']; d=C/v['path']; n=a['queries']
        assert v['reconstruction']['exact'] and n>=4
        with np.load(d/'original.npz') as f:
            acts=f['actions']; assert digest(acts)==a['actions']
        mid=[(2*j+1)*n//8 for j in range(4)]
        close=np.flatnonzero(acts[:,6]>0)
        sel=[0]
        if len(close):sel.extend([int(close[0]//8),int(close[0]//8)+2])
        branch=list(dict.fromkeys(x for x in sel+[n//3,2*n//3,n-1] if x<n))[:3]
        assert len(branch)==3
        for i in sorted(set(mid+branch)):
            k=f"{a['task']}-{a['reset']}-{i}"
            assert k not in result
            result[k]=dict(path=str((d/f'q{i:03d}.npz').relative_to(C)),mid=i in mid,branch=i in branch,executed=min(8,a['steps']-8*i))
    assert sum(r['mid'] for r in result.values())==80 and sum(r['branch'] for r in result.values())==60
    return result
def model(tag):
    torch.set_grad_enabled(False)
    if tag=='T':return initialize_readonly(str(P/'spatial'),7)
    if tag=='L':return load_l()
    ctx,base=apply(4 if tag in 'PH' else 2)
    if tag in 'RH':
        d=P/f'train{tag}01'
        g=json.load(open(d/'gate.json'))
        assert g['gate']==f'PASS_{tag}_TRAIN1000' and sha(d/'adapter.pt')==g['adapter']
        a=torch.load(d/'adapter.pt',map_location='cpu',weights_only=True)
        attach_state(ctx[1],a)
        assert frozen_digest((('model',ctx[1]),('action_head',ctx[2]),('proprio',ctx[3])),set(a))==g['frozen']
    return ctx
def replay(out,tag):
    start=time.monotonic()
    rows=cases()
    cfg,m,h,p,proc=model(tag)
    assert not any(x.requires_grad for z in (m,h,p) for x in z.parameters())
    original=m.predict_action
    hashes=[]
    def traced(*args,**kw):
        inputs={}
        for k in ('pixel_values','input_ids','attention_mask','proprio'):
            if k not in kw:continue
            x=kw[k]
            if torch.is_tensor(x):x=x.detach().cpu().contiguous().view(torch.uint8).numpy()
            inputs[k]=digest(x)
        assert {'pixel_values','input_ids','proprio'}<=set(inputs)
        hashes.append(inputs)
        return original(*args,**kw)
    m.predict_action=traced
    data={};processed={}
    for key in list(rows)+[next(iter(rows))]:
        path=C/rows[key]['path']
        with np.load(path,allow_pickle=False) as f:
            obs=dict(full_image=f['image'],wrist_image=f['wrist_image'],state=f['state'])
            hashes.clear()
            raw=np.asarray(ev.get_action(cfg,m,obs,str(f['instruction'].item()),processor=proc,action_head=h,proprio_projector=p,noisy_action_projector=None,use_film=False))
            assert len(hashes)==1 and raw.shape==(8,7) and np.isfinite(raw).all()
            if tag=='L':assert np.array_equal(raw,f['raw'])
            if key in data:assert np.array_equal(raw,data[key]) and hashes[0]==processed[key]
            data[key]=raw.copy();processed[key]=hashes[0]
    np.savez(out/'actions.npz',**data)
    (out/'inputs.json').write_text(json.dumps(processed,sort_keys=True))
    (out/'result.json').write_text(json.dumps(dict(tag=tag,n=len(data),processed=sha(out/'inputs.json'),actions=sha(out/'actions.npz'),seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())))
def run(out):
    out.mkdir()
    rows=cases();results=[]
    (out/'cases.json').write_text(json.dumps(rows))
    for tag in 'LTNPRH':
        assert not (C/'STOP_NEW_GPU').exists()
        d=out/tag;d.mkdir()
        r=subprocess.run([sys.executable,'-u',__file__,str(d),tag],stdout=open(d/'run.log','x'),stderr=subprocess.STDOUT)
        (d/'exit').write_text(str(r.returncode));r.check_returncode()
        v=json.load(open(d/'result.json'))
        assert not results or results[0]['processed']==v['processed']
        results.append(v)
    metrics={}
    with np.load(out/'T/actions.npz') as ref:
        for tag in 'NPLRH':
            with np.load(out/tag/'actions.npz') as pred:
                scores={}
                for key,x in rows.items():
                    if not x['mid']:continue
                    y=pred[key];z=ref[key]
                    delta=y[:,:6]-z[:,:6]
                    scores[key]=np.stack([np.linalg.norm(delta[:,:3],axis=1),np.linalg.norm(delta[:,3:],axis=1),(y[:,6]>.5)!=(z[:,6]>.5)],1)
                metrics[tag]={}
                for label in ('executed','tail','all'):
                    parts=[a[:rows[k]['executed']] if label=='executed' else a[rows[k]['executed']:] if label=='tail' else a for k,a in scores.items()]
                    x=np.concatenate(parts)
                    metrics[tag][label]=dict(n=len(x),mean=x.mean(0).tolist() if len(x) else None)
                (out/tag/'errors.json').write_text(json.dumps({k:v.tolist() for k,v in scores.items()},allow_nan=False))
    (out/'gate.json').write_text(json.dumps(dict(gate='PASS_MATCHED_NATIVE_REPLAY_80',rows=results,metrics=metrics),allow_nan=False))
if __name__=='__main__':
    if len(sys.argv)==3:replay(Path(sys.argv[1]),sys.argv[2])
    else:run(Path(sys.argv[1]))

