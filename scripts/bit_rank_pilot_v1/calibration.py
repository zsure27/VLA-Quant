"""One fixed calibration experiment, reused 32 offline training samples. No policy rollouts."""
from pathlib import Path
import sys, os, json, subprocess, hashlib, time, shutil, math
P=Path(__file__).resolve().parent
S=P/'payload/source-v2'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def single(b,g,out):
    import experiments.robot.openvla_utils as u
    u.update_auto_map=lambda *a,**k:None
    u.check_model_logic_mismatch=lambda *a,**k:None
    from qvla import calibrate_official_quant as c
    program=S/'qvla/calibrate_official_quant.py'
    assert Path(c.__file__).resolve()==program and sha(program)=='06fe7e46a2702980d37daf3c7f50dcc8605c8d874bc581321d84e39a76fd8ce6'
    sys.argv=list(map(str,[program,'--method','awq','--bits',b,'--group-size',g,'--awq-search','official-block','--checkpoint',P/'spatial','--samples-dir',P/'payload/inputs/calibration80','--official-root',Path(os.environ['R'])/'sources/official-quantization-pinned-v2','--targets-file',S/'configs/qvla-connected-422.txt','--num-samples',32,'--seed',7,'--max-rows',1024,'--max-output-rows',256,'--clip-tokens',128,'--output',out/'profile.pt','--summary-json',out/'summary.json']))
    (out/'argv.json').write_text(json.dumps(sys.argv))
    c.main()
def verify(out,b,g):
    import torch
    p=out/'profile.pt'
    data=torch.load(p,map_location='cpu',weights_only=False)
    assert data['checkpoint_identity']['sha256']==json.load(open(P/'inputs-gate.json'))['checkpoint_required']
    assert (data['bits'],data['group_size'],data['activation_bits'],data['num_samples'])==(b,g,16,32)
    assert len(data['entries'])==422 and len(data['block_scales'])==len(data['block_equivalence'])==32
    def finite(v):
        if torch.is_tensor(v):assert torch.isfinite(v).all()
        elif isinstance(v,float):assert math.isfinite(v)
        elif isinstance(v,(list,tuple,dict)):
            for z in v.values() if isinstance(v,dict) else v:finite(z)
    finite(data)
    return dict(bits=b,group=g,sha256=sha(p),bytes=p.stat().st_size,entries=422,samples=data['sample_sha256'])
def run(root,teacher):
    assert json.load(open(P/teacher/'gate.json'))['gate']=='PASS_SPATIAL_BF16_TEACHER_REPLAY'
    assert (P/(teacher+'.exit')).read_text().strip()=='0'
    root.mkdir(exist_ok=False)
    rows=[]
    for b,g in [(2,64),(2,128),(4,64)]:
        assert not (P/'STOP_NEW_GPU').exists() and shutil.disk_usage(P).free>12*2**30
        out=root/f'w{b}g{g}';out.mkdir()
        t=time.time()
        proc=subprocess.run([sys.executable,'-u',__file__,str(b),str(g),str(out)],stdout=open(out/'calibrate.log','x'),stderr=subprocess.STDOUT)
        (out/'exit').write_text(str(proc.returncode))
        proc.check_returncode()
        r=verify(out,b,g);r['seconds']=time.time()-t
        rows.append(r)
        assert rows[0]['samples']==r['samples']
        (out/'verified.json').write_text(json.dumps(r))
    (root/'gate.json').write_text(json.dumps(dict(gate='PASS_RECALIBRATED_AWQ_PROFILES_ONLY',rows=rows)))
if __name__=='__main__':
    if len(sys.argv)==4:single(int(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]))
    else:run(Path(sys.argv[2]),sys.argv[1])
