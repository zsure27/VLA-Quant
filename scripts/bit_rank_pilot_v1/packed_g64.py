"""G64 packed storage -> BF16 dot, FP32 accumulation. Only the reference is unpacked globally."""
from pathlib import Path
import json, time, torch, triton, triton.language as tl
import torch.nn.functional as F

@triton.jit
def dot_g64(X,W,S,Z,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,B:tl.constexpr):
    m=tl.program_id(0)*64+tl.arange(0,64)
    n=tl.program_id(1)*64+tl.arange(0,64)
    a=tl.zeros((64,64),tl.float32)
    for g in range(0,K//64):
        k=g*64+tl.arange(0,64)
        x=tl.load(X+m[:,None]*K+k[None,:],mask=m[:,None]<M,other=0.)
        w=tl.load(W+n[:,None]*(K//(8//B))+k[None,:]//(8//B)).to(tl.int32)
        s=tl.load(S+n*(K//64)+g).to(tl.float32)
        z=tl.load(Z+n*(K//64)+g).to(tl.float32)
        v=(w>>((k[None,:]%(8//B))*B))&((1<<B)-1)
        d=((v.to(tl.float32)-z[:,None])*s[:,None]).to(tl.bfloat16)
        a+=tl.dot(x,tl.trans(d))
    tl.store(Y+m[:,None]*N+n[None,:],a,mask=m[:,None]<M)

def pack(q,b):
    assert b in (2,4) and q.dtype==torch.uint8 and q.max().item()<2**b
    return sum(q[:,j::8//b]<<(b*j) for j in range(8//b)).contiguous()

def linear(x,w,s,z,b):
    assert x.is_contiguous() and x.dtype==torch.bfloat16 and b in (2,4)
    m,k=x.shape
    n=w.shape[0]
    assert k%64==n%64==0 and w.shape==(n,k*b//8) and s.shape==z.shape==(n,k//64)
    assert all(v.is_contiguous() and v.device==x.device for v in (w,s,z))
    y=x.new_empty(m,n)
    dot_g64[(triton.cdiv(m,64),n//64)](x,w,s,z,y,m,n,k,b,num_warps=4,num_stages=3)
    return y

def run(out):
    torch.manual_seed(7)
    out=Path(out)
    out.mkdir(exist_ok=False)
    rows=[]
    for n,k in [(4096,4096),(11008,4096),(4096,11008)]:
        x=torch.randn(537,k,device='cuda',dtype=torch.bfloat16)
        for b in (2,4):
            q=torch.randint(0,2**b,(n,k),device='cuda',dtype=torch.uint8)
            s=(torch.rand(n,k//64,device='cuda')*.005+.00025).bfloat16()
            z=torch.randint(0,2**b,(n,k//64),device='cuda',dtype=torch.uint8)
            w=pack(q,b)
            def call():return linear(x,w,s,z,b)
            for i in range(8//b):
                assert torch.equal((w>>(b*i))&((1<<b)-1),q[:,i::8//b])
            ref=((q.view(n,-1,64).float()-z.unsqueeze(-1))*s.unsqueeze(-1)).bfloat16().view(n,k)
            y=call()
            assert torch.equal(y,call()) and torch.isfinite(y).all()
            yr=F.linear(x,ref)
            rel=((y.float()-yr.float()).norm()/yr.float().norm()).item()
            assert rel<0.003,rel
            for r in ([0,8,16] if b==2 else [0,8]):
                if r:
                    A,B=[torch.randn(*sz,device='cuda',dtype=x.dtype)*.01 for sz in [(r,k),(n,r)]]
                def f():return call()+F.linear(F.linear(x,A),B) if r else call()
                if r:
                    assert torch.equal(F.linear(F.linear(x,A),torch.zeros_like(B))+y,y)
                assert torch.isfinite(f()).all()
                for i in range(50):f()
                torch.cuda.synchronize()
                events=[torch.cuda.Event(enable_timing=True) for _ in range(201)]
                for i in range(200):
                    events[i].record()
                    f()
                events[-1].record()
                torch.cuda.synchronize()
                ms=[a.elapsed_time(c) for a,c in zip(events,events[1:])]
                rows.append(dict(shape=[537,k,n],bits=b,rank=r,relative_l2=rel,bytes=w.numel()+2*s.numel()+z.numel()+2*r*(n+k),cuda_ms=ms,p50_ms=sorted(ms)[99],p95_ms=sorted(ms)[189]))
            del ref,q,w,y,yr
    (out/'kernel.json').write_text(json.dumps(dict(gate='PASS_PACKED_G64_SYNTHETIC_ONLY',scope='seed7 synthetic OFT linear shapes 537 rows; not model, policy or latency comparison',torch=torch.__version__,triton=triton.__version__,gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated(),rows=rows),allow_nan=False))
if __name__=='__main__':
    import sys
    run(sys.argv[1])
