import io,zipfile,urllib.request as u
URL='https://zenodo.org/records/18762168/files/earnings25.zip?download=1'
SIZE=12044542618
def fetch(a,b):
    with u.urlopen(u.Request(URL,headers={'Range':f'bytes={a}-{b-1}'}),timeout=90) as r:
        assert r.headers['Content-Range']==f'bytes {a}-{b-1}/{SIZE}'
        data=r.read()
        assert len(data)==b-a
        return data
class Remote:
    def __init__(self):
        self.pos=0
        self.start=12044455373
        self.tail=fetch(self.start,SIZE)
    def seek(self,n,whence=0):
        self.pos=[0,self.pos,SIZE][whence]+n
        return self.pos
    def tell(self):return self.pos
    def seekable(self):return True
    def read(self,n=-1):
        a=self.pos
        self.pos=SIZE if n<0 else min(SIZE,a+n)
        if a>=self.start:return self.tail[a-self.start:self.pos-self.start]
        return fetch(a,self.pos)

from combined.corpus import FILE
import json,hashlib
CACHE=FILE.parent/'earnings25-18762168'
if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    meta=json.load(u.urlopen('https://zenodo.org/api/records/18762168'))
    print(meta['created'],meta['updated'],meta['metadata']['publication_date'],flush=True)
    (CACHE/'record.json').write_text(json.dumps(meta))
    z=zipfile.ZipFile(Remote())
    for key in ['LICENSE','README.md','testset-full/dataset_card.json','testset-full/data.jsonl']:
        data=z.read('earnings-25/'+key)
        print(key,len(data),hashlib.sha256(data).hexdigest(),flush=True)
        (CACHE/key.split('/')[-1]).write_bytes(data)
