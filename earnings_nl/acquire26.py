"""Public research snapshot. Local-only, no transcript redistribution."""
from combined.corpus import FILE
import urllib.request as http,hashlib,time
REV='7bae3243fcf2dcd9412872950a664e1522770904'
HASH='1bb1353baaaea418e17d36ea5a31248bd1babfa8e7194d83d19b5cddfd405873'
PARQUET=FILE.parent/(REV+'.parquet')
URL='https://huggingface.co/datasets/Rogersurf/earnings-call-transcripts/resolve/'+REV+'/transcripts_clean.parquet'
SIZE=440093708
def verify():
    with PARQUET.open('rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==HASH
if __name__=='__main__':
    for i in range(10):
        start=PARQUET.stat().st_size if PARQUET.exists() else 0
        if start==SIZE:break
        try:
            with http.urlopen(http.Request(URL,headers={'Range':f'bytes={start}-'}),timeout=90) as r:
                assert r.headers['Content-Range']==f'bytes {start}-{SIZE-1}/{SIZE}'
                with PARQUET.open('ab') as f:
                    while chunk:=r.read(1024**2):
                        f.write(chunk)
                        if f.tell()%(25*1024**2)==0:print(f.tell(),flush=True)
        except OSError as e:
            print(e,flush=True)
            time.sleep(3)
    verify()
    print('Verified')
