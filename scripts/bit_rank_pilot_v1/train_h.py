"""Matched H training on fresh AWQ. Each invocation starts from the immutable initial factors."""
from np_replay import *
from types import SimpleNamespace
import torch
from diagnostics.probe import predict
from qvla.extended_peft import attach_state
def read(p):return torch.load(p,map_location='cpu',weights_only=True)
def save_json(p,d):p.write_text(json.dumps(d,allow_nan=False))
def frozen_digest(modules, excluded):
    """Stream every frozen parameter AND buffer, including action/proprio/B1."""
    import hashlib
    import torch
    h = hashlib.sha256()
    for prefix, model in modules:
        for name, value in sorted(model.state_dict().items()):
            if prefix == "model" and name in excluded:
                continue
            if not torch.isfinite(value).all():
                raise ValueError(f"Nonfinite frozen tensor: {prefix}.{name}")
            h.update(f"{prefix}.{name}:{value.dtype}:{tuple(value.shape)}".encode())
            h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def copy_state(model, state):
    import torch
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in state.items():
            if name not in params or params[name].shape != value.shape:
                raise ValueError(f"Reload shape/name mismatch: {name}")
            params[name].copy_(value.to(params[name]))



def train(args):
    started=time.monotonic()
    torch.set_grad_enabled(False)
    args.output.mkdir()
    init=P/'initH01'
    g=json.load(open(init/'gate.json'))
    assert g['gate']=='PASS_H_R8_INIT_ONLY' and (P/'initH01.exit').read_text().strip()=='0'
    assert sha(init/'initial-adapter.pt')==g['sha256'] and g['rank']==8 and g['bits']==4
    assert sha(P/'np_replay.py')=='275167680deb6b9f247153143fb2544edc82f8b4de9246cb32b29eea90894b31'
    spec=dict(learning_rate=1e-4,weight_decay=.01,beta=.1,gradient_clip_norm=1.,order_seed=7,checkpoint_steps=[100,250,500,1000],max_stage_seconds=1200)
    if args.steps==1000:
        prior=json.load(open(P/'smokeH01/gate.json'))
        assert (P/'smokeH01.exit').read_text().strip()=='0' and prior['gate']=='PASS_H_SMOKE10' and prior['source']==sha(Path(__file__)) and prior['initial']==g['sha256']
    inputs=P/'payload/inputs'
    cache=inputs/'inherited-pretraining-cache'
    targets=read(cache/'teacher-targets.pt')
    paths=sorted((inputs/'student80').glob('sample-*.npz'))
    assert len(paths)==80 and set(targets)=={p.name for p in paths}
    hashes=json.load(open(cache/'teacher-input-hashes.json'))
    ctx,base=apply(4)
    assert all(g[k]==v for k,v in base.items())
    cfg,model,head,proprio,processor=ctx
    def act(p):
        raw,y,hs=predict(p,*ctx,state_space="policy_normalized_proprio")
        assert hs==hashes[p.name] and y.shape==(8,7) and torch.isfinite(raw).all() and torch.isfinite(y).all()
        return y
    ref=act(paths[0])
    assert torch.equal(ref,read(P/'np01/w4/actions.pt')[paths[0].name])
    initial=read(init/'initial-adapter.pt')
    names={k.split('.awq_recovery_lora.')[0] for k in initial}
    assert len(names)==224 and all(n.startswith('language_model.') for n in names)
    attach_state(model,initial,names)
    named={n:p for n,p in model.named_parameters() if p.requires_grad}
    assert set(named)==set(initial) and len(named)==448 and sum(p.numel() for p in named.values())==19988480
    zero={k:torch.zeros_like(v) for k,v in initial.items() if k.endswith('.1.weight')}
    copy_state(model,zero)
    assert torch.equal(ref,act(paths[0]))
    copy_state(model,initial)
    first=act(paths[0])
    assert not torch.equal(first,ref)
    source_hashes={'trainer':sha(Path(__file__))}
    SPEC=Path(__file__)
    clock=time.monotonic()
    excluded = set(named)
    frozen_modules = (("model", model), ("action_head", head), ("proprio", proprio))
    before = frozen_digest(frozen_modules, excluded)
    from qvla.action_jacobian_batch import load_sample
    from qvla.extended_proprio import prepare_policy_inputs
    cached = [(p.name, *prepare_policy_inputs(load_sample(p), cfg, model, processor,
                                              torch.device("cuda:0"))) for p in paths]
    optimizer = torch.optim.AdamW(list(named.values()), lr=spec["learning_rate"], weight_decay=spec["weight_decay"])
    generator = torch.Generator(device="cpu").manual_seed(spec["order_seed"])
    sequence, trace = [], []
    order = []
    with torch.enable_grad():
        for step in range(args.steps):
            if step % len(paths) == 0:
                order = torch.randperm(len(paths), generator=generator).tolist()
            name, inputs, state = cached[order[step % len(paths)]]
            optimizer.zero_grad(set_to_none=True)
            _, hidden = model.predict_action(**inputs, unnorm_key=cfg.unnorm_key, do_sample=False,
                proprio=state, proprio_projector=proprio, action_head=head, noisy_action_projector=None, use_film=False)
            prediction = head.predict_action(hidden).reshape(-1, 7).float()
            if prediction.shape != (8, 7) or not torch.isfinite(prediction).all():
                raise ValueError("Nonfinite/malformed training action")
            loss = torch.nn.functional.smooth_l1_loss(prediction, targets[name].cuda().float(), beta=spec["beta"])
            if not torch.isfinite(loss): raise ValueError("Nonfinite loss")
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in named.values()):
                raise ValueError("Missing or nonfinite gradient on an expected adapter parameter")
            norm = torch.nn.utils.clip_grad_norm_(list(named.values()), spec["gradient_clip_norm"], error_if_nonfinite=True)
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in named.values()): raise ValueError("Nonfinite updated adapter")
            sequence.append(name)
            if step + 1 in spec["checkpoint_steps"]:
                torch.save({n: p.detach().cpu().clone() for n, p in named.items()},
                           args.output / f"checkpoint-{step + 1:04d}.pt")
            if step == 0 or (step + 1) % 10 == 0:
                trace.append({"step": step + 1, "loss": float(loss), "gradient_norm": float(norm), "sample": name})
            if (step + 1) % 100 == 0 or step + 1 == args.steps:
                temporary = args.output / "progress-adapter.tmp"
                torch.save({n: p.detach().cpu() for n, p in named.items()}, temporary)
                temporary.replace(args.output / "progress-adapter.pt")
                save_json(args.output / "progress.json", {"completed_steps": step + 1,
                    "source_sha256": source_hashes, "spec_sha256": sha(SPEC),
                    "note": "Safety checkpoint, not a canonical artifact or automatic resume approval"})
                print(json.dumps(trace[-1]), flush=True)
            if time.monotonic() - started > spec["max_stage_seconds"]:
                raise TimeoutError("Preregistered stage time budget exhausted")
    after = frozen_digest(frozen_modules, excluded)
    if before != after: raise ValueError("Frozen base/head/proprio/B1 changed during training")
    state = {n: p.detach().cpu().clone() for n, p in named.items()}
    state_path = args.output / "adapter.pt"
    torch.save(state, state_path)

    ref=act(paths[0])
    assert not torch.equal(first,ref)
    copy_state(model,zero)
    saved=read(state_path)
    copy_state(model,saved)
    assert torch.equal(ref,act(paths[0]))
    if args.steps==1000:assert prior['sequence']==sequence[:10] and prior['frozen']==before
    control=json.load(open(P/'train01/gate.json'))
    assert before!=control['frozen'] and sequence==control['sequence'][:args.steps] and spec==control['spec']
    save_json(args.output/'gate.json',dict(gate='PASS_H_SMOKE10' if args.steps==10 else 'PASS_H_TRAIN1000',source=sha(Path(__file__)),initial=g['sha256'],frozen=before,sequence=sequence,trace=trace,steps=args.steps,adapter=sha(state_path),spec=spec,peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-started,training_and_checks_seconds=time.monotonic()-clock))
if __name__=='__main__':
    if sys.argv[1]=='audit':
        o=Path(sys.argv[2]); gate=json.load(open(o/'gate.json'))
        assert gate['gate'] in ('PASS_H_SMOKE10','PASS_H_TRAIN1000') and gate['adapter']==sha(o/'adapter.pt') and len(gate['sequence'])==gate['steps']==int(sys.argv[3])
        assert gate['trace'][0]['gradient_norm']>0 and gate['trace'][-1]['gradient_norm']>0
    else:
        assert sys.argv[1] in ('10','1000')
        train(SimpleNamespace(steps=int(sys.argv[1]),output=Path(sys.argv[2])))
