"""Check November artifacts and pin the pre-December inference interface."""
from earnings_nl.get_encoder import BASE
import urllib.request as u,base64,hashlib,json,time
REV='87c1e2a2475abded49425f3ce97598a87da0be7a'
API='https://api.github.com/repos/Shivesh777/NoLBERT-Mentions/git/'
def get(s):
    for i in range(6):
        try:return json.load(u.urlopen(API+s,timeout=20))
        except OSError:time.sleep(i+1)
    raise RuntimeError(s)
def verify(items):
    for path,digest in items.items():
        f=BASE/path
        if path in ['kit/config.py','kit/predict.py']:f=BASE/'nov'/path
        b=f.read_bytes()
        assert digest==hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest(),path
if __name__=='__main__':
    tree=get('trees/'+REV+'?recursive=1')
    assert tree['sha']==REV
    items={r['path']:r['sha'] for r in tree['tree'] if r['type']=='blob' and ((r['path'].startswith('heads/nolbert_mentions/main_') and r['path'].endswith('.pt')) or r['path'] in ['kit/config.py','kit/predict.py','kit/head.py','kit/encoders.py'])}
    assert len(items)==17
    for path in ['kit/config.py','kit/predict.py']:
        f=BASE/'nov'/path
        f.parent.mkdir(parents=True,exist_ok=True)
        f.write_bytes(base64.b64decode(get('blobs/'+items[path])['content']))
    verify(items)
    (BASE/'nov/tree.json').write_text(json.dumps(items,indent=2))
    print('Verified all 13 heads and November inference code')
