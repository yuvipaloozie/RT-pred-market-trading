"""Fetch the authors' model with pinned Git blob verification. Never execute on download."""
from pathlib import Path
import os,urllib.request as u,json,hashlib,time,concurrent.futures
BASE=Path(os.environ['LOCALAPPDATA'])/'mentions_research/nolbert'
VERSIONS={'NoLBERT-Mentions':'d10bc6b281b394490d83a7d06841a185794e71cc','NoLBERT-Calls':'bbfbe42915e75e1b27e4848e723030d5cdcadd1a'}
MODEL=BASE/'models/nolbert_calls_2023'
def fetch(job):
    name,rev,r=job
    path=r['path']
    dest=BASE/path if 'Mentions' in name else MODEL/Path(path).name
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():b=dest.read_bytes()
    else:
        for i in range(6):
            try:
                with u.urlopen(f'https://raw.githubusercontent.com/Shivesh777/{name}/{rev}/{path}',timeout=100) as f:b=f.read()
                if len(b)==r['size']:break
            except OSError as e:print(path,e,flush=True)
            time.sleep(2+i)
        else:raise ValueError(path)
    assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==r['sha'],path
    if not dest.exists():dest.write_bytes(b)
    print(path,len(b),flush=True)
    return str(dest.relative_to(BASE)),hashlib.sha256(b).hexdigest()
def main():
    jobs=[]
    for name,rev in VERSIONS.items():
        tree=json.load(u.urlopen(f'https://api.github.com/repos/Shivesh777/{name}/git/trees/{rev}?recursive=1'))
        assert tree['sha']==rev
        for r in tree['tree']:
            p=r['path']
            if r['type']!='blob':continue
            if p.startswith('model/nolbert_calls_2023/') or ('Mentions' in name and (p.startswith(('heads/nolbert_mentions/main_full/','heads/nolbert_mentions/main_text/')) or p in ['LICENSE','kit/config.py','kit/predict.py','kit/encoders.py','kit/head.py','kit/tests/check_encoder.py','kit/tests/reference_embeddings.json'])):jobs.append((name,rev,r))
    with concurrent.futures.ThreadPoolExecutor(5) as pool:manifest=dict(pool.map(fetch,jobs))
    b=b''.join(p.read_bytes() for p in sorted(MODEL.glob('*.part-*')))
    digest=hashlib.sha256(b).hexdigest()
    assert digest in (MODEL/'SHA256SUMS').read_text()
    (MODEL/'model.safetensors').write_bytes(b)
    manifest[str((MODEL/'model.safetensors').relative_to(BASE))]=digest
    (BASE/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Verified',digest)
if __name__=='__main__':main()
