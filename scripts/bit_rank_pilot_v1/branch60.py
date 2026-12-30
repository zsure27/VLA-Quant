"""Paired one-chunk interventions using cached native predictions and live L continuation."""
from replay80 import cases
from dev_l import *
def run(out):
    start=time.monotonic()
    d=P/'replay01'
    assert (P/'replay01.exit').read_text().strip()=='0' and sha(d/'gate.json')=='657c40e3893241ed3054e25dc92b4d80ed978f1706ee704c8b2d354a75c5020c'
    g=json.load(open(d/'gate.json'))
    assert g['gate']=='PASS_MATCHED_NATIVE_REPLAY_80' and len({r['processed'] for r in g['rows']})==1
    assert sha(d/'cases.json')=='dab8f13513d6fdc5b113aa85c9abf6cb367a16e62511458371f57cf5c9b35f64'
    records=cases()
    assert records==json.load(open(d/'cases.json'))
    data={}
    for r in g['rows']:
        tag=r['tag']
        assert (d/tag/'exit').read_text()=='0' and sha(d/tag/'actions.npz')==r['actions'] and sha(d/tag/'inputs.json')==r['processed']
        if tag in 'LRH':
            with np.load(d/tag/'actions.npz') as f:data[tag]=dict(f)
    out.mkdir()
    cfg,m,h,p,proc=load_l()
    suite=benchmark.get_benchmark_dict()['libero_spatial']()
    size=ev.get_image_resize_size(cfg)
    rows=[]
    for key,v in records.items():
        if not v['branch']:continue
        t,r,q=map(int,key.split('-'))
        f=P/v['path']
        with np.load(f) as file:snap=dict(file)
        assert np.array_equal(data['L'][key],snap['raw'])
        with np.load(f.parent/'original.npz') as file:orig=dict(file)
        for tag in ('RH' if len(rows)%4==0 else 'HR'):
            assert not (P/'STOP_NEW_GPU').exists() and shutil.disk_usage(out).free>6*2**30
            case=out/(key+'-'+tag);case.mkdir()
            clock=time.monotonic()
            env,label=ev.get_libero_env(suite.get_task(t),cfg.model_family,resolution=cfg.env_img_res)
            init=suite.get_task_init_states(t)[r]
            assert np.array_equal(init,orig['initial'])
            try:
                env.reset();obs=env.set_init_state(init)
                for _ in range(10):obs,_,_,_=env.step(ev.get_libero_dummy_action(cfg.model_family))
                for i,a in enumerate(orig['actions'][:8*q]):
                    obs,_,done,_=env.step(a.tolist())
                    assert not done and np.array_equal(env.get_sim_state(),orig['states'][i])
                o,_=ev.prepare_observation(obs,size)
                for name,x in dict(image=o['full_image'],wrist_image=o['wrist_image'],state=o['state'],instruction=label,sim=env.get_sim_state()).items():
                    assert np.array_equal(snap[name],x),(key,tag,name)
                with f.with_suffix('.rng').open('rb') as stream:restore(pickle.load(stream))
                prefix=time.monotonic()-clock
                steps=q*8;done=False;actions=[];states=[];blocks=[];poses=[]
                while steps<220 and not done:
                    if not blocks:raw=data[tag][key].copy()
                    else:
                        o,_=ev.prepare_observation(obs,size)
                        raw=np.asarray(ev.get_action(cfg,m,o,label,processor=proc,action_head=h,proprio_projector=p,noisy_action_projector=None,use_film=False))
                    assert raw.shape==(8,7) and np.isfinite(raw).all()
                    blocks.append(raw.copy())
                    for a in raw:
                        action=ev.process_action(a.copy(),cfg.model_family)
                        obs,_,done,_=env.step(action.tolist())
                        actions.append(action);states.append(env.get_sim_state().copy());steps+=1
                        poses.append(np.concatenate([obs[k] for k in ('robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos')]))
                        if done or steps==220:break
                assert np.isfinite(states).all() and np.isfinite(poses).all() and (done or steps==220)
                path=case/'suffix.npz'
                np.savez_compressed(path,states=states,poses=poses,actions=actions,raw=blocks)
                row=dict(key=key,tag=tag,prefix_exact=True,task=t,reset=r,boundary=q,success=bool(done),steps=steps,remaining_queries=len(blocks),cached_queries=1,live_L_queries=len(blocks)-1,prefix_seconds=prefix,total_seconds=time.monotonic()-clock,sha=sha(path))
                (case/'result.json').write_text(json.dumps(row))
                rows.append(row)
            finally:env.close()
    assert len(rows)==len({(x['key'],x['tag']) for x in rows})==120
    (out/'gate.json').write_text(json.dumps(dict(gate='PASS_PAIRED_SINGLE_CHUNK_60',rows=rows,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())))
if __name__=='__main__':run(Path(sys.argv[1]))
