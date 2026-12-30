"""Validate both HTML containers against the registered source MP4s and frame archives."""
from html.parser import HTMLParser
import base64
import json
import hashlib
import argparse

from round1.codec import check, sha256
from round3.protocol import load_json
from .data import root
from .package import sections


class Page(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.ids=set()
        self.x=None
        self.files={}
        self.buf=[]
        self.payload=None

    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        for attr in ("src","href"):
            if a.get(attr,"").startswith(("http","//")):
                raise ValueError("external dependency")
        ident=a.get("id")
        if ident is not None:
            check(ident not in self.ids,"report integrity")
            self.ids.add(ident)
        if tag=="script" and ident:
            self.x=ident

    def handle_data(self,data):
        if self.x:self.buf.append(data)

    def handle_endtag(self,tag):
        if tag=="script" and self.x:
            text="".join(self.buf)
            if self.x=="dataset":
                self.payload=json.loads(text)
            else:
                self.files[self.x]=hashlib.sha256(base64.b64decode(text,validate=True)).hexdigest()
            self.x=None
            self.buf=[]


def verify(file,embed):
    obj=Page()
    obj.feed(file.read_text(encoding="utf8"))
    obj.close()
    payload=obj.payload
    check(payload["inline"]==embed,"report integrity")
    check(len(payload["clips"])==60 and len(payload["sections"])>=7,"report integrity")
    check(len(obj.files)==60*(1+embed),"report integrity")
    for i,r in enumerate(payload["clips"]):
        check(len(r["reports"])==6 and r["video"]["r_frame_rate"]=="30/1" and
              r["frames"]==int(r["video"]["nb_read_frames"]),"wrong media metadata")
        check(obj.files["track"+str(i)]==r["projection"]["sha256"],"report integrity")
        if embed:check(obj.files["media"+str(i)]==r["video"]["sha256"],"report integrity")
        else:check(hashlib.sha256((file.parent/r["file"]).read_bytes()).hexdigest()==r["video"]["sha256"],"report integrity")
    print("OK",file.name,len(obj.files),file.stat().st_size,hashlib.sha256(file.read_bytes()).hexdigest(),flush=True)
    payload.pop("inline")
    return payload



def run(trial,folder,name):
    check(all(x.isidentifier() for x in (trial,folder,name)),"folder names")
    d=root()/folder
    x=verify(d/"index.html",False)
    y=verify(root()/(name+".html"),True)
    check(x==y and x["sections"]==sections(trial),"summary comparison changed")
    p=d/"manifest.json"
    obj=load_json(p)
    q=load_json(d/"projections.json")
    check(x["lock"]==sha256(p)==q["manifest"] and sha256(d/"plan.json")==obj["plan"],
          "raw manifest changed")
    for i,item in enumerate(x["clips"]):
        check(dict(**obj["clips"][i],projection=q["items"][i])==item,"row mismatch")
        check(sha256(d/"frames"/(item["key"]+".bin"))==item["projection"]["sha256"],"frame data")
    print("BUNDLES_VERIFIED",len(x["clips"]),sum(r["frames"] for r in x["clips"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--trial",default="http")
    p.add_argument("--folder",default="review")
    p.add_argument("--name",default="Round8_Offline")
    a=p.parse_args()
    run(a.trial,a.folder,a.name)
