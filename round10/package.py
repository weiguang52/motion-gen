"""Self-contained, offline review. Cross-link the full-resolution MP4 files as an option."""
import base64
from pathlib import Path
import json
import re
from round1.codec import check,sha256
from round3.protocol import load_json,write
from .measures import ROLES
from .data import root


def inline(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c")


def embed(path):
    return base64.b64encode(path.read_bytes()).decode("ascii")


def verify(d,r):
    key=r["key"]
    n=r["frames"]
    check(re.fullmatch(r"[0-9]{2,3}_[a-z]+",key) is not None,"invalid clip name")
    check([v["role"] for v in r["reports"]]==list(ROLES),"bad columns")
    check(r["file"]=="videos/"+key+".mp4" and int(r["video"]["nb_read_frames"])==n and
          r["video"]["sha256"]==sha256(d/r["file"]),"changed video")
    j=r["trace_turn"]
    bounds=[*r["joins"],n]
    check((j is None and not r["traces"]) or (j is not None and len(r["traces"])==8 and
          all(len(x["mm"])==bounds[j+1]-bounds[j] for x in r["traces"])), "wrist curves")
    a=d/"frames"/(key+".bin")
    check(a.stat().st_size==8*342*n and sha256(a)==r["projection"]["sha256"],"broken frame stream")
    return a


def pack():
    d=root()/"review"
    source=d/"manifest.json"
    original=sha256(source)
    manifest=load_json(source)
    check(sha256(d/"plan.json")==manifest["plan"],"changed video index")
    rows=manifest["clips"]
    check(81<=len(rows)<=157 and len(set(v["key"] for v in rows))==len(rows),"incomplete video index")
    from .onset import records, markers
    data=records()
    media=[]
    slim=[]
    for r in rows:
        key=r["key"]
        raw=verify(d,r)
        media.append('<script id="frames-'+key+'" type="application/octet-stream">'+embed(raw)+'</script>')
        slim.append({**{k:v for k,v in r.items() if k not in ("video","reports")},
            "onset":markers(r,data),
            "reports":[{k:v for k,v in item.items() if k!="hashes"} for item in r["reports"]]})
    from .zoom import targets
    index=d/"closeups/index.json"
    directory=load_json(index)
    keys=[v["key"] for v in directory["items"]]
    check(keys==[r["key"] for r in targets()],"missing closeups")
    frames={r["key"]:r["frames"] for r in rows}
    count=0
    for row in directory["items"]:
        key=row["key"]
        check(row["file"]==key+".json","invalid closeup name")
        f=index.parent/row["file"]
        check(sha256(f)==row["sha256"],"changed closeup")
        z=load_json(f)
        check(z["input"]==original and z["source"]==directory["source"] and len(z["events"])==2,"mismatched zoom")
        for arm,items in enumerate(z["events"]):
            check(len(items)>=2,"no context for event")
            for item in items:
                check(20<=item["frame"]<frames[key] and
                      [v["role"] for v in item["views"]]==list(ROLES[arm::2]),"bad snapshot")
                for v in item["views"]:
                    check(len(v["images"])==2 and all(base64.b64decode(s,validate=True).startswith(b"\xff\xd8")
                          for s in v["images"]),"invalid JPEG")
                    count+=2
        media.append('<script id="close-'+key+'" type="application/json">'+inline(z)+'</script>')
    template=Path(__file__).with_name("review.html")
    html=template.read_text(encoding="utf-8").replace("@@HASH@@",original).replace("@@DATA@@",inline(slim))
    check(html.count("@@MEDIA@@")==1,"no projection placeholder")
    pages={}
    preview=[]
    for name in ("noise","arc","proof","diagonal","clap","salute","chain"):
        matches=[r for r in slim if r["group"]==name or r["actions"]==[name]]
        check(matches,"empty preview "+name)
        if name in ("salute","chain"):
            lane="display" if name=="salute" else "passed"
            matches.sort(key=lambda r:all(all(q[lane]) for q in r["reports"][-2:]))
        preview.append(matches[0])
        if name in ("arc","proof","noise") and len(matches)>1:
            failure=next((r for r in matches[1:] if r["why"] in ("again","fragile","stress","miss")),matches[-1])
            if name=="arc":
                failure=next((r for r in matches[1:] if r["actions"]==["wave_l"] and r["frames"]==110
                              and r["why"]=="fragile"),failure)
            if name=="proof":
                failure=next((r for r in matches[1:] if r["why"]=="again" and r["frames"]==200),failure)
            preview.append(failure)
    quick={r["key"] for r in preview}
    for path,report,prefix in [(root()/"Round10_Review.html","Round10_Report.html","review/"),
                                (root()/"Round10_Quick.html","Round10_Report.html","review/"),
                                (d/"index.html","../Round10_Report.html","")]:
        light=path.name=="Round10_Quick.html"
        html_page=html.replace(inline(slim),inline(preview)) if light else html
        other=("Round10_Review.html" if light else "Round10_Quick.html")
        html_page=html_page.replace("@@FULL@@",("" if prefix else "../")+other).replace(
                    "@@OTHER@@","打开全部片段" if light else "精简审阅")
        parts=html_page.replace("@@REPORT@@",report).replace("@@PREFIX@@",prefix).split("@@MEDIA@@")
        check("@@" not in "".join(parts),"unfilled placeholder")
        tmp=path.with_suffix(".pending")
        with tmp.open("w",encoding="utf-8") as out:
            out.write(parts[0])
            for item in media:
                if light and not any(("-"+k+'"') in item[:60] for k in quick):
                    continue
                out.write(item+"\n")
            out.write(parts[1])
        tmp.replace(path)
        pages[str(path.relative_to(root()))]=sha256(path)
    summary=dict(preview=[r["key"] for r in preview],pages=pages,n=len(rows),frames=sum(v["frames"] for v in rows),
              closeups=len(keys),images=count,input=original,index=sha256(index),
              template=sha256(template),code=sha256(Path(__file__)))
    write(d/"package.json",summary)
    print("STANDALONE_OK",summary,flush=True)


if __name__=="__main__":
    pack()
