"""Run the published inference method on the CPU. Cache only local, content-addressed vectors."""
import sys,os,json,hashlib,gzip,time
from earnings_nl.get_encoder import BASE,MODEL
from earnings_nl.november import verify,REV
import numpy as np,pandas as pd
from pathlib import Path
P=Path(__file__).parent/'processed'
os.environ['NM_MODELS']=str(MODEL.parent)
os.environ['HF_HUB_OFFLINE']='1'

def run():
    manifest=json.loads((BASE/'manifest.json').read_text())
    for name,sha in manifest.items():
        assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==sha,name
    verify(json.loads((BASE/'nov/tree.json').read_text()))
    sys.path[:0]=[str(BASE/'nov/kit'),str(BASE/'kit')]
    import torch,transformers
    from predict import MentionModel,split_passages,load_encoder,load_head,FEATS,query_text,embed_texts,P_LEN,Q_LEN
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    name='nolbert_calls_2023'
    # Deliberately omit the supplied combiner. Refits use prior local settlements only.
    model=MentionModel.__new__(MentionModel)
    model.tok,model.enc,model.device=load_encoder(name,'cpu')
    ref=json.loads((BASE/'kit/tests/reference_embeddings.json').read_text())[name]
    import ast
    literals=ast.parse((BASE/'kit/tests/check_encoder.py').read_text(encoding='utf8'))
    sentences=next(ast.literal_eval(n.value) for n in literals.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='SENTENCES')
    assert model.tok(sentences,truncation=True,max_length=P_LEN)['input_ids']==ref['token_ids']
    e=embed_texts(model.tok,model.enc,'cpu',sentences,P_LEN)
    cos=(e*np.array(ref['emb'])).sum(1)
    assert cos.min()>.9995,cos
    print('Reference cosine',cos.min(),flush=True)
    def heads(kind,n):
        hs=[load_head(str(f),'cpu') for f in sorted((BASE/'heads/nolbert_mentions'/kind).glob('head_seed*.pt'))]
        assert len(hs)==n and all(i['d']==768 and i['encoder']==name for _,i in hs)
        return hs
    full=heads('main_full',10)
    text=heads('main_text',3)
    assert full[0][1]['feats']==FEATS
    f=pd.read_csv(P/'neural_inputs.csv',keep_default_na=False)
    titles=pd.read_csv(P.parent.parent/'earnings_v2/processed/predictions.csv',usecols=['ticker','yes_sub_title'],keep_default_na=False)
    f=f.merge(titles,on='ticker',validate='1:1',how='left')
    with gzip.open(BASE/'local_turns.json.gz','rt',encoding='utf8') as src:docs={k:split_passages(v) for k,v in json.load(src).items()}
    print(len(docs),'calls',sum(map(len,docs.values())),'passages',flush=True)
    cache=BASE/'vectors'/REV
    cache.mkdir(exist_ok=True,parents=True)
    def encode(strings,length):
        key=hashlib.sha256(json.dumps([length,strings]).encode()).hexdigest()
        dest=cache/(key+'.npy')
        if not dest.exists():
            v=embed_texts(model.tok,model.enc,'cpu',strings,length,batch=12)
            with dest.with_suffix('.tmp').open('wb') as stream:np.save(stream,v.astype('float16'))
            dest.with_suffix('.tmp').replace(dest)
        return torch.from_numpy(np.load(dest).astype('float32'))
    queries=list(dict.fromkeys(query_text(w) for w in f.yes_sub_title))
    vectors=encode(queries,Q_LEN)
    by_query=dict(zip(queries,vectors))
    def cached(strings,length):
        if length==Q_LEN:return torch.stack([by_query[s] for s in strings])
        return encode(strings,length)
    model._embed=cached
    result=[]
    start=time.monotonic()
    for i,(symbol,g) in enumerate(f.groupby('symbol'),1):
        assert g.doc1.nunique()==g.doc2.nunique()==1
        calls=[docs.get(g[k].iloc[0],[]) for k in ('doc1','doc2')]
        words=g.yes_sub_title.tolist()
        hist=g[FEATS].to_dict('records')
        z=g[['ticker','symbol','latest']].copy()
        z['prior_calls']=sum(bool(p) for p in calls)
        z['passages']=sum(map(len,calls))
        model.heads=full
        z['Full']=model.predict(words,*calls,history=hist)
        z['Null']=model.predict(words,[],[],history=hist)
        model.heads=text
        z['Text']=model.predict(words,*calls,history=hist)
        result.append(z)
        print(i,symbol,len(words),sum(map(len,calls)),round(time.monotonic()-start,2),flush=True)
    out=pd.concat(result)
    assert len(out)==len(f) and out[['Full','Null','Text']].apply(lambda x:x.between(0,1)).all().all()
    assert np.allclose(out.loc[out.passages==0,'Full'],out.loc[out.passages==0,'Null'])
    out.to_csv(P/'neural.csv',index=False)
    (P/'encoder.json').write_text(json.dumps(dict(revision=REV,encoder_sha256=hashlib.sha256((MODEL/'model.safetensors').read_bytes()).hexdigest(),cosine=cos.tolist(),torch=torch.__version__,transformers=transformers.__version__,heads=10,text_heads=3,docs=len(docs),passages=sum(map(len,docs.values())),queries=len(queries)),indent=2))
if __name__=='__main__':run()
