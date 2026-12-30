"""Complete the 20 L development trajectories. Reconstruction controls never count as independent cases."""
from dev_l import *
def complete(out):
    assert sha(P/'dev_l.py')=='a69f3d6d2e84ca69fa541312a528f00fa278a4c45034c901a5bb12c9316e208f'
    old=P/'devL01'
    gate=json.load(open(old/'gate.json'))
    assert gate['gate']=='PASS_L_RECONSTRUCT_TWO' and (P/'devL01.exit').read_text().strip()=='0'
    paired={}
    def audit(d,a,b):
        k=(a['task'],a['reset'])
        assert k not in paired and k==(b['task'],b['reset'])
        assert json.load(open(d/'original.json'))==a and json.load(open(d/'reconstruction.json'))==b
        for name,row in [('original',a),('reconstruction',b)]:
            with np.load(d/(name+'.npz'),allow_pickle=False) as v:
                assert digest(v['actions'])==row['actions'] and digest(v['states'])==row['states'] and digest(v['initial'])==row['initial']
                assert v['actions'].shape==(row['steps'],7) and len(v['states'])==row['steps']
        assert 0<a['steps']<=220 and a['queries']==(a['steps']+7)//8
        assert all((d/f'q{i:03d}.{ext}').is_file() for i in range(a['queries']) for ext in ('npz','rng'))
        paired[k]=dict(path=str(d.relative_to(P)),original=a,reconstruction=b)
    for a,b in gate['rows']:
        assert b['exact'] and not b['mismatch']
        audit(old/f"t{a['task']}-r5",a,b)
    assert set(paired)=={(0,5),(1,5)}
    out.mkdir()
    start=time.monotonic()
    ctx=load_l()
    suite=benchmark.get_benchmark_dict()['libero_spatial']()
    keys=[(t,r) for t in range(10) for r in (5,15)]
    for task,reset in keys:
        if (task,reset) in paired:continue
        assert not (P/'STOP_NEW_GPU').exists()
        d=out/f't{task}-r{reset}';d.mkdir()
        state=rng()
        a=rollout(ctx,suite,task,reset,d)
        restore(state)
        b=rollout(ctx,suite,task,reset,d,a)
        audit(d,a,b)
    assert set(paired)==set(keys)
    passed=all(v['reconstruction']['exact'] for v in paired.values())
    (out/'gate.json').write_text(json.dumps(dict(gate='PASS_L_RECONSTRUCT_20' if passed else 'DIAGNOSTIC_ONLY_REPLAY_MISMATCH',rows=[paired[k] for k in keys],seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),new_cases=18)))
if __name__=='__main__':complete(Path(sys.argv[1]))
