"""Spatial development only. Reset plus deterministic prefix replay instead of injecting partial simulator state."""
from np_replay import *
import numpy as np,torch,random,pickle,shutil
from qvla.extended_peft import attach_state
from experiments.robot.libero import run_libero_eval as ev
from libero.libero import benchmark
from train_l import frozen_digest
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def rng():
    return random.getstate(),np.random.get_state(),torch.random.get_rng_state(),torch.cuda.get_rng_state()
def restore(state):
    random.setstate(state[0]);np.random.set_state(state[1]);torch.random.set_rng_state(state[2]);torch.cuda.set_rng_state(state[3])
def load_l():
    torch.set_grad_enabled(False)
    for stage,tag in [('train01','L'),('trainR01','R'),('trainH01','H')]:
        gate=json.load(open(P/stage/'gate.json'))
        assert gate['gate']==f'PASS_{tag}_TRAIN1000' and (P/(stage+'.exit')).read_text().strip()=='0'
        assert sha(P/stage/'adapter.pt')==gate['adapter']
    gate=json.load(open(P/'train01/gate.json'))
    ctx,base=apply(2)
    cfg,m,h,p,proc=ctx
    assert cfg.num_open_loop_steps==8 and cfg.num_steps_wait==10 and cfg.task_suite_name=='libero_spatial' and cfg.seed==7
    assert ev.TASK_MAX_STEPS[cfg.task_suite_name]==220
    a=torch.load(P/'train01/adapter.pt',map_location='cpu',weights_only=True)
    assert len(a)==448 and all(torch.isfinite(x).all() for x in a.values())
    attach_state(m,a)
    assert not any(x.requires_grad for x in m.parameters())
    assert frozen_digest((('model',m),('action_head',h),('proprio',p)),set(a))==gate['frozen']
    return ctx
def rollout(ctx,suite,task,reset,out,reference=None):
    start=time.monotonic()
    cfg,m,h,p,proc=ctx
    size=ev.get_image_resize_size(cfg)
    env,label=ev.get_libero_env(suite.get_task(task),cfg.model_family,resolution=cfg.env_img_res)
    init=suite.get_task_init_states(task)[reset]
    mismatch=[];steps=0;q=0;done=False;actions=[];states=[]
    try:
        env.reset(); obs=env.set_init_state(init)
        for _ in range(10):obs,_,_,_=env.step(ev.get_libero_dummy_action(cfg.model_family))
        while not done and steps<220:
            assert shutil.disk_usage(out).free>6*2**30
            o,_=ev.prepare_observation(obs,size)
            snap=dict(image=o['full_image'].copy(),wrist_image=o['wrist_image'].copy(),state=o['state'].copy(),instruction=np.array(label),sim=env.get_sim_state().copy())
            assert all(np.isfinite(v).all() for k,v in snap.items() if k!='instruction')
            path=out/f'q{q:03d}.npz'
            if reference is None:
                with path.with_suffix('.rng').open('xb') as f:pickle.dump(rng(),f)
            elif path.exists():
                with path.with_suffix('.rng').open('rb') as f:restore(pickle.load(f))
            raw=np.asarray(ev.get_action(cfg,m,o,label,processor=proc,action_head=h,proprio_projector=p,noisy_action_projector=None,use_film=False))
            assert raw.shape==(8,7) and np.isfinite(raw).all()
            snap['raw']=raw.copy()
            if reference is None:np.savez_compressed(path,**snap)
            elif path.exists():
                with np.load(path,allow_pickle=False) as d:
                    for k,v in snap.items():
                        if not np.array_equal(d[k],v):mismatch.append([q,k])
            else:mismatch.append([q,'new_boundary'])
            q+=1
            for a in raw:
                action=ev.process_action(a.copy(),cfg.model_family)
                assert np.isfinite(action).all()
                obs,_,done,_=env.step(action.tolist())
                actions.append(action);states.append(env.get_sim_state().copy());steps+=1
                if done or steps==220:break
        assert np.isfinite(states).all()
        key='original' if reference is None else 'reconstruction'
        np.savez_compressed(out/(key+'.npz'),actions=actions,states=states,initial=init)
        row=dict(task=task,reset=reset,seed=7,env_seed=0,initial=digest(init),steps=steps,queries=q,success=bool(done),actions=digest(actions),states=digest(states),mismatch=mismatch,seconds=time.monotonic()-start)
        if reference is not None:
            row['exact']=not mismatch and all(row[k]==reference[k] for k in ('initial','steps','queries','success','actions','states'))
        (out/(key+'.json')).write_text(json.dumps(row))
        return row
    finally:env.close()
def main(out):
    out.mkdir()
    start=time.monotonic()
    ctx=load_l()
    suite=benchmark.get_benchmark_dict()['libero_spatial']()
    rows=[]
    for task in (0,1):
        assert not (P/'STOP_NEW_GPU').exists()
        d=out/f't{task}-r5';d.mkdir()
        state=rng()
        a=rollout(ctx,suite,task,5,d)
        restore(state)
        b=rollout(ctx,suite,task,5,d,a)
        rows.append([a,b])
    passed=all(b['exact'] for a,b in rows)
    (out/'gate.json').write_text(json.dumps(dict(gate='PASS_L_RECONSTRUCT_TWO' if passed else 'DIAGNOSTIC_ONLY_REPLAY_MISMATCH',rows=rows,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())))
if __name__=='__main__':main(Path(sys.argv[1]))
