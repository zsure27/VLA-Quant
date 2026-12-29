"""Spatial-only T. Same-state BF16 teacher replay on historical student training observations."""
from pathlib import Path
import sys,time,json,torch
from parent_check import P,check,sha
from diagnostics.probe import initialize_readonly,predict
from qvla.baseline_contract import checkpoint_identity
def run(out):
    started=time.monotonic()
    out.mkdir(exist_ok=False)
    g=check()
    assert g==json.load(open(P/'inputs-gate.json'))
    assert checkpoint_identity(P/'spatial')['sha256']==g['checkpoint_required']
    a=P/'payload/inputs'
    cache=a/'inherited-pretraining-cache'
    expected=torch.load(cache/'teacher-targets.pt',map_location='cpu',weights_only=True)
    hashes=json.load(open(cache/'teacher-input-hashes.json'))
    paths=sorted((a/'student80').glob('sample-*.npz'))
    assert len(paths)==80 and set(expected)==set(hashes)==set(p.name for p in paths)
    cfg,m,h,pr,processor=initialize_readonly(str(P/'spatial'),7)
    torch.backends.cuda.matmul.allow_tf32=False
    assert all(not p.requires_grad for module in [m,h,pr] for p in module.parameters())
    assert m.language_model.config._attn_implementation=='sdpa'
    rows=[]
    with torch.no_grad():
        for p in paths+[paths[0],paths[-1]]:
            raw,y,inputs=predict(p,cfg,m,h,pr,processor,state_space='policy_normalized_proprio')
            assert raw.shape==y.shape==(8,7) and torch.isfinite(y).all() and torch.isfinite(raw).all()
            r=dict(name=p.name,input_match=inputs==hashes[p.name],target_match=torch.equal(y,expected[p.name]),max_abs=float((y-expected[p.name]).abs().max()))
            rows.append(r)
            if not r['input_match'] or not r['target_match']:
                (out/'first-divergence.json').write_text(json.dumps(r));raise ValueError(r)
    result=dict(gate='PASS_SPATIAL_BF16_TEACHER_REPLAY',teacher=g['teacher'],n=80,repeats=2,checkpoint=g['checkpoint_required'],rows=rows,elapsed_s_including_load=time.monotonic()-started,peak_bytes=torch.cuda.max_memory_allocated())
    (out/'gate.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':run(Path(sys.argv[1]))