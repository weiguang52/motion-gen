"""Bounded, pickle-free NPZ framing for the trusted local HY subprocess."""
import io,json,zipfile,math,re
import numpy as np
MAX_BYTES=64*1024*1024


def encode_packet(value):
    arrays={}
    def walk(x):
        if isinstance(x,np.ndarray):
            if x.dtype.hasobject:raise ValueError('Object arrays forbidden')
            if x.nbytes>MAX_BYTES or len(arrays)>=64:raise ValueError('IPC arrays exceed limits')
            name='a'+str(len(arrays));arrays[name]=x
            return {'__ndarray__':name}
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,dict):return {k:walk(v) for k,v in x.items()}
        if isinstance(x,(tuple,list)):return [walk(v) for v in x]
        return x
    tree=walk(value)
    arrays['__meta__']=np.frombuffer(json.dumps(tree,allow_nan=False,separators=(',',':')).encode(),dtype=np.uint8)
    buf=io.BytesIO();np.savez(buf,**arrays);data=buf.getvalue()
    if len(data)>MAX_BYTES:raise ValueError('IPC packet too large')
    return data


def decode_packet(data):
    if not 0<len(data)<=MAX_BYTES:raise ValueError('Invalid IPC packet size')
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        infos=z.infolist()
        if len(infos)>65 or sum(i.file_size for i in infos)>MAX_BYTES:raise ValueError('Oversized IPC archive')
        if len({i.filename for i in infos})!=len(infos):raise ValueError('Duplicate IPC members')
        for info in infos:
            if info.compress_type!=zipfile.ZIP_STORED or not re.fullmatch(r'(?:a[0-9]+|__meta__)\.npy',info.filename):
                raise ValueError('Unexpected IPC member')
            with z.open(info) as member:
                version=np.lib.format.read_magic(member)
                if version==(1,0):shape,_,dtype=np.lib.format.read_array_header_1_0(member)
                elif version==(2,0):shape,_,dtype=np.lib.format.read_array_header_2_0(member)
                else:raise ValueError('Unsupported IPC array version')
                if dtype.hasobject or len(shape)>8 or any(d<0 or d>MAX_BYTES for d in shape):raise ValueError('Invalid IPC array shape/type')
                size=math.prod(shape)*dtype.itemsize
                if size>MAX_BYTES or member.tell()+size!=info.file_size:raise ValueError('IPC array declared size mismatch')
    with np.load(io.BytesIO(data),allow_pickle=False) as loaded:
        meta=loaded['__meta__']
        if meta.dtype!=np.uint8 or meta.ndim!=1 or len(meta)>1024*1024:raise ValueError('Invalid IPC metadata')
        tree=json.loads(meta.tobytes())
        def walk(x):
            if isinstance(x,dict) and set(x)=={'__ndarray__'}:
                arr=loaded[x['__ndarray__']]
                if arr.dtype.hasobject:raise ValueError('Object arrays forbidden')
                return arr.copy()
            if isinstance(x,dict):return {k:walk(v) for k,v in x.items()}
            if isinstance(x,list):return [walk(v) for v in x]
            return x
        return walk(tree)
