"""Local-only copy of the public historical corpus. Keep content outside OneDrive."""
import os, pathlib, urllib.request as http, time,hashlib,json
REV='dc9b436a0d8e02e62e393e1616a497fcd54b8b6c'
BASE='https://huggingface.co/datasets/Bose345/sp500_earnings_transcripts'
FILE=pathlib.Path(os.environ.get('LOCALAPPDATA',str(pathlib.Path.home())))/'mentions_research'/f'{REV}.parquet'
if __name__=='__main__':
    FILE.parent.mkdir(exist_ok=True)
    url=BASE+'/resolve/'+REV+'/parquet_files/part-0.parquet'
    meta=json.load(http.urlopen(BASE.replace('/datasets/','/api/datasets/')+'/tree/'+REV+'/parquet_files'))[0]
    print(meta,flush=True)
    for attempt in range(8):
        start=FILE.stat().st_size if FILE.exists() else 0
        if start==meta['size']:break
        try:
            with http.urlopen(http.Request(url,headers={'Range':f'bytes={start}-'}),timeout=60) as r:
                assert r.headers.get('Content-Range','').startswith(f'bytes {start}-')
                with FILE.open('ab') as f:
                    while (b:=r.read(2**20)):
                        f.write(b)
        except OSError as e:
            print(e,flush=True)
            time.sleep(3)
    with FILE.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==meta['lfs']['oid']
    print('Verified',flush=True)
