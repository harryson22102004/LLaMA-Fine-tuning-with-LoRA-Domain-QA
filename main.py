import torch, torch.nn as nn
import math
 
class LoRALayer(nn.Module):
    """Low-Rank Adaptation layer."""
    def __init__(self, in_f, out_f, rank=4, alpha=16):
        super().__init__()
        self.rank=rank; self.alpha=alpha; self.scaling=alpha/rank
        self.lora_A=nn.Parameter(torch.zeros(rank,in_f))
        self.lora_B=nn.Parameter(torch.zeros(out_f,rank))
        nn.init.kaiming_uniform_(self.lora_A,a=math.sqrt(5))
    def forward(self,x): return (x@self.lora_A.T@self.lora_B.T)*self.scaling
 
class LinearWithLoRA(nn.Module):
    def __init__(self, linear, rank=4, alpha=16):
        super().__init__()
        self.linear=linear; self.lora=LoRALayer(linear.in_features,linear.out_features,rank,alpha)
        for p in self.linear.parameters(): p.requires_grad=False
    def forward(self,x): return self.linear(x)+self.lora(x)
 
def inject_lora(model, rank=4, alpha=16, target_modules=['q_proj','v_proj']):
    for name,module in model.named_modules():
        for target in target_modules:
            if hasattr(module,target):
                orig=getattr(module,target)
                if isinstance(orig,nn.Linear):
                    setattr(module,target,LinearWithLoRA(orig,rank,alpha))
    return model
 
class TinyTransformer(nn.Module):
    def __init__(self,vocab=1000,dim=64,heads=4,layers=2):
        super().__init__()
        self.emb=nn.Embedding(vocab,dim)
        self.q_proj=nn.Linear(dim,dim); self.v_proj=nn.Linear(dim,dim)
        self.out=nn.Linear(dim,vocab)
    def forward(self,x):
        h=self.emb(x); q=self.q_proj(h); v=self.v_proj(h)
        attn=torch.softmax(q@q.transpose(-2,-1)/h.shape[-1]**0.5,-1)
        return self.out(attn@v)
 
model=TinyTransformer()
total_before=sum(p.numel() for p in model.parameters())
model=inject_lora(model,rank=4,alpha=16,target_modules=['q_proj','v_proj'])
trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
total_after=sum(p.numel() for p in model.parameters())
print(f"Total params: {total_after:,}")
print(f"Trainable (LoRA only): {trainable:,} ({trainable/total_after:.1%})")
x=torch.randint(0,1000,(2,32))
out=model(x)
print(f"Output shape: {out.shape}")
