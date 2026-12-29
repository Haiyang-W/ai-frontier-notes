"""Data of 第二部分图 8.5: bytes that autograd keeps alive during one forward + backward pass.

A saved_tensors_hooks pair counts the unique storages saved for the backward pass (weights excluded),
for a small 8-layer Transformer with and without per-layer checkpointing. The two modes run
alternately, so drift does not bias the comparison; the overhead is also timed without the hooks.

    python3 src/llm-basics-part1/figs/pt_memory.py out.json      (CPU, about 2 minutes)
"""
import sys
import torch, torch.nn as nn, torch.nn.functional as F, time, json
from torch.utils.checkpoint import checkpoint
torch.manual_seed(0); torch.set_num_threads(6)
V,d,H,L,T,B=8192,512,8,8,512,8
class Block(nn.Module):
    def __init__(s):
        super().__init__(); s.n1=nn.RMSNorm(d); s.n2=nn.RMSNorm(d)
        s.qkv=nn.Linear(d,3*d,bias=False); s.o=nn.Linear(d,d,bias=False)
        s.w1=nn.Linear(d,1408,bias=False); s.w3=nn.Linear(d,1408,bias=False); s.w2=nn.Linear(1408,d,bias=False)
    def forward(s,x):
        q,k,v=s.qkv(s.n1(x)).chunk(3,-1)
        q,k,v=[t.view(B,T,H,d//H).transpose(1,2) for t in(q,k,v)]
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(B,T,d)
        x=x+s.o(a); y=s.n2(x)
        return x+s.w2(F.silu(s.w1(y))*s.w3(y))
class LM(nn.Module):
    def __init__(s):
        super().__init__(); s.e=nn.Embedding(V,d); s.b=nn.ModuleList(Block() for _ in range(L)); s.n=nn.RMSNorm(d); s.u=nn.Linear(d,V,bias=False)
    def forward(s,x,ck=False,mark=None):
        x=s.e(x)
        for i,b in enumerate(s.b):
            x=checkpoint(b,x,use_reentrant=True) if ck else b(x)
            if mark: mark(f"f{i+1}")
        return s.u(s.n(x))
m=LM(); P={p.untyped_storage().data_ptr() for p in m.parameters()}
print("params",sum(p.numel() for p in m.parameters())/1e6)
class Track:
    def __init__(s): s.ref={}; s.cur=0; s.log=[]; s.t0=time.perf_counter()
    def rec(s,tag=None): s.log.append((time.perf_counter()-s.t0,s.cur,tag))
    def add(s,t):
        k=t.untyped_storage().data_ptr()
        if k in P: return None
        if k not in s.ref: s.ref[k]=0; s.cur+=t.untyped_storage().nbytes(); s.rec()
        s.ref[k]+=1; return k
    def rm(s,k,n):
        s.ref[k]-=1
        if s.ref[k]==0: del s.ref[k]; s.cur-=n; s.rec()
class Hd:
    __slots__=("t","k","n","tr")
    def __init__(h,t,tr): h.t=t.detach(); h.tr=tr; h.n=t.untyped_storage().nbytes(); h.k=tr.add(t)
    def __del__(h):
        if h.k is not None: h.tr.rm(h.k,h.n)
def run(ck):
    ids=torch.randint(V,(B,T+1)); m.zero_grad(); tr=Track()
    with torch.autograd.graph.saved_tensors_hooks(lambda t:Hd(t,tr), lambda h:h.t):
        z=m(ids[:,:-1],ck,tr.rec); loss=F.cross_entropy(z.view(-1,V),ids[:,1:].reshape(-1)); del z
        tr.rec("loss"); loss.backward(); tr.rec("end")
    return tr
def bare(ck):
    ids=torch.randint(V,(B,T+1)); m.zero_grad(); t=time.perf_counter()
    F.cross_entropy(m(ids[:,:-1],ck).view(-1,V),ids[:,1:].reshape(-1)).backward()
    return time.perf_counter()-t
import statistics as st, gc
for _ in range(3): bare(0); bare(1); run(0); run(1)
R={0:[],1:[]}
for i in range(20):
    for ck in((0,1) if i%2 else (1,0)): R[ck].append(bare(ck))
print("no hooks: plain",st.median(R[0]),"ckpt",st.median(R[1]),"overhead %",(st.median(R[1])/st.median(R[0])-1)*100)
Q={0:[],1:[]}
for i in range(15):
    for ck in((0,1) if i%2 else (1,0)): Q[ck].append(run(ck)); gc.collect()
out={}
for ck in(0,1):
    Q[ck].sort(key=lambda t:t.log[-1][0]); tr=Q[ck][7]; out[ck]=tr.log
    print(ck,"peak",max(x[1] for x in tr.log)/1e6,"total",tr.log[-1][0],"fwd",[x[0] for x in tr.log if x[2]=="loss"])
print("with hooks overhead %",(out[1][-1][0]/out[0][-1][0]-1)*100)
json.dump(out,open(sys.argv[1],"w"))
