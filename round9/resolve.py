"""Equal parameter average of adjacent training stages. One fixed model per run."""
import torch
from round1.codec import check,sha256
from round3.protocol import write,load_json
from round6.train import snapshot
from round7.learn import SEEDS,restore
from .data import root
from .guard import weights as stage_weights


def model(seed):
    a,first=stage_weights(seed,"cpu","s800")
    b,second=stage_weights(seed,"cpu","guard")
    for k,t in a.named_buffers():
        check(torch.equal(t,b.get_buffer(k)),"different language or parts")
    with torch.no_grad():
        for k,t in a.named_parameters():
            t.lerp_(b.get_parameter(k),.5)
    return a,[first["sha256"],second["sha256"]]


def make():
    for seed in SEEDS:
        d=root()/"mid"/str(seed)
        d.mkdir(exist_ok=False,parents=True)
        net,inputs=model(seed)
        h=snapshot(d/"flow.npz",net)
        write(d/"verified.json",dict(seed=seed,sha256=h,sources=inputs,alpha=.5))
        print("MIDDLE",seed,weights(seed,"cpu","mid")[1]["sha256"])


def weights(seed,device="cuda",stage="guard"):
    if stage!="mid":
        return stage_weights(seed,device,stage)
    base,inputs=model(seed)
    d=root()/"mid"/str(seed)
    meta=load_json(d/"verified.json")
    f=d/"flow.npz"
    check(meta==dict(seed=seed,sha256=sha256(f),sources=inputs,alpha=.5),"average identity")
    net=restore(f,"cpu")
    check(all(torch.equal(t,net.state_dict()[k]) for k,t in base.state_dict().items()),"average parity")
    return net.to(device),meta


if __name__=="__main__":
    make()
