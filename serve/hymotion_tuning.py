"""Move immutable, non-buffer upstream RoPE tables once, without recalculation."""
import torch


def move_rotary_tables(network,device):
    moved=0;seen=set()
    for module in network.modules():
        rope=getattr(module,'rotary_emb',None)
        if rope is None or id(rope) in seen:continue
        seen.add(id(rope));freqs=rope.freqs_cis
        if isinstance(freqs,tuple):
            if not all(isinstance(x,torch.Tensor) for x in freqs):raise TypeError('Unknown RoPE table type')
            rope.freqs_cis=tuple(x.to(device=device) for x in freqs)
        elif isinstance(freqs,torch.Tensor):rope.freqs_cis=freqs.to(device=device)
        else:raise TypeError('Unknown RoPE table type')
        moved+=1
    return moved
