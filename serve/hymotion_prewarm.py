"""Optional, bounded startup response-LRU filling with validated request rows."""
import json,time
from pathlib import Path


def fill_response_cache(path,backend,cache,normalize,max_items=32):
    rows=json.loads(Path(path).read_text())
    if not isinstance(rows,list) or len(rows)>min(max_items,cache.max_entries):
        raise ValueError('Prewarm list exceeds configured item/cache limit')
    requests=[]
    for row in rows:
        if not isinstance(row,dict) or set(row)-{'text','num_frames','motion_length','seed','sampling_steps','guidance_scale'}:
            raise ValueError('Prewarm supports only stateless generation fields')
        requests.append(normalize(row))
    # Validate the entire list before any inference starts.
    report=[]
    for request in requests:
        start=time.perf_counter();payload,status=cache.sample('hymotion_lite',request,backend.sample,enabled=True)
        if status=='SKIP_CAPACITY':raise ValueError('Prewarm response exceeds cache byte limit')
        report.append(dict(text=request['text'],frames=request['num_frames'],seed=request.get('seed'),cache=status,bytes=len(payload),elapsed_s=time.perf_counter()-start))
    # A list exceeding the byte budget must not silently evict early entries.
    keys={cache.key('hymotion_lite',request) for request in requests}
    if not keys.issubset(cache.entries):raise ValueError('Prewarm list exceeds cache byte capacity')
    return report
