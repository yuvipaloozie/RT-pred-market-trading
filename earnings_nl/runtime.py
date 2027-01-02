"""Resumable download of the Windows PyPI wheel, verified against PyPI metadata."""
from earnings_nl.get_encoder import BASE
import json,urllib.request as u,hashlib,time,concurrent.futures
def main():
    item=next(r for r in json.load(u.urlopen('https://pypi.org/pypi/torch/2.8.0/json'))['urls'] if 'cp312-cp312-win_amd64' in r['filename'])
    root=BASE/'wheel'
    root.mkdir(exist_ok=True)
    size=item['size']
    step=2**21
    def chunk(a):
        b=min(size,a+step)
        dest=root/f'{a:09d}.part'
        if dest.exists() and dest.stat().st_size==b-a:return dest
        for i in range(10):
            try:
                with u.urlopen(u.Request(item['url'],headers={'Range':f'bytes={a}-{b-1}'}),timeout=40) as r:
                    assert r.headers['Content-Range']==f'bytes {a}-{b-1}/{size}'
                    data=r.read()
                    if len(data)==b-a:
                        dest.write_bytes(data)
                        return dest
            except OSError as e:print(a,e,flush=True)
            time.sleep(i+1)
        raise IOError(a)
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        files=list(pool.map(chunk,range(0,size,step)))
    wheel=root/item['filename']
    with wheel.open('wb') as f:
        for p in files:f.write(p.read_bytes())
    with wheel.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==item['digests']['sha256']
    print(wheel,'verified',flush=True)
if __name__=='__main__':main()
