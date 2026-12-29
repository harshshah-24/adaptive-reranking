"""Run from pilot/local. The test grades never enter the sample or index."""
import hashlib, json, time, csv, re, unicodedata
from pathlib import Path
import numpy as np
import duckdb, torch
from transformers import BertTokenizerFast, BertModel, BertForSequenceClassification
torch.set_num_threads(4)
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
print('device', device, flush=True)
def digest(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
for f,h in [('examples','4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a'),('products','25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265')]:
    assert digest(f+'.parquet')==h, f
def norm(x): return ' '.join(unicodedata.normalize('NFKC',x or '').split())
db=duckdb.connect(config={'memory_limit':'2700MB','threads':1})
db.execute("""create view ex as select * from 'examples.parquet' where product_locale='us'""")
groups={}
held={norm(q).casefold() for q, in db.execute("select distinct query from ex where split='test'").fetchall()}
for q,i in db.execute("select distinct query, query_id from ex where split='train' and small_version=1 order by query_id").fetchall():
    key=norm(q).casefold()
    if key and key not in held: groups.setdefault(key,(norm(q),i))
sample=[groups[k] for k in sorted(groups,key=lambda x:hashlib.sha256(('42:'+x).encode()).digest())[:1000]]
assert len(sample)==1000
db.execute("create table sample_ids(query_id bigint)")
db.executemany("insert into sample_ids values (?)", [(i,) for q,i in sample])
db.execute("""create view catalog as select product_id,product_title,product_brand,product_color,product_bullet_point,product_description from 'products.parquet' where product_locale='us'""")
n,unique=db.execute("select count(*),count(distinct product_id) from catalog").fetchone()
print('pool',len(groups),'catalog',n,unique,flush=True)
assert n==unique and n>=500
def rows():
    cur=db.execute('select * from catalog')
    while batch:=cur.fetchmany(1024):
        yield [(r[0],'\n'.join(filter(None,map(norm,r[1:])))) for r in batch]
def load(path,cls):
    tok=BertTokenizerFast(tokenizer_file=path+'/tokenizer.json')
    model=cls.from_pretrained(path, local_files_only=True).eval().to(device)
    if device=='mps':model.half()
    return tok,model
bi='intfloat/e5-small-v2'
ce='cross-encoder/ms-marco-MiniLM-L6-v2'
tok,m=load(bi,BertModel)
@torch.inference_mode()
def encode(xs,query=False):
    batch=tok([('query: ' if query else 'passage: ')+x for x in xs],padding=True,truncation=True,max_length=64 if query else 192,return_tensors='pt').to(device)
    z=m(**batch).last_hidden_state.float()
    a=batch.attention_mask.unsqueeze(-1)
    return torch.nn.functional.normalize((z*a).sum(1)/a.sum(1),dim=1).cpu().numpy()
Q=np.concatenate([encode([q for q,i in sample[j:j+64]],True) for j in range(0,1000,64)])
assert Q.shape==(1000,384) and np.isfinite(Q).all()
t=time.time()
ids=[]
offset=0
for chunk in rows():
    fn=Path(f'vecs-{device}-{offset:08d}.npy')
    ids.extend(k for k,v in chunk)
    if not fn.exists():
        feats=np.concatenate([encode([v for k,v in chunk[j:j+64]]) for j in range(0,len(chunk),64)])
        assert np.isfinite(feats).all()
        with open('pending.npy','wb') as f:np.save(f,feats)
        Path('pending.npy').replace(fn)
    offset+=len(chunk)
    if offset==1024 or offset%51200==0 or offset==n: print('indexed',offset,'elapsed',round(time.time()-t),flush=True)
assert offset==n
del m
if device=='mps':torch.mps.empty_cache()
print('exact search',flush=True)
ranks=np.empty((1000,0),int)
scores=np.empty((1000,0),np.float32)
for start in range(0,n,4096):
    X=np.concatenate([np.load(f'vecs-{device}-{a:08d}.npy') for a in range(start,min(start+4096,n),1024)])
    sim=Q@X.T
    # Each block and earlier equal-score candidates are in ID order.
    merged=np.hstack([scores,sim])
    order=np.argsort(-merged,axis=1,kind='stable')[:,:40]
    indices=np.hstack([ranks,np.broadcast_to(np.arange(start,start+len(X)),sim.shape)])
    scores=np.take_along_axis(merged,order,axis=1)
    ranks=np.take_along_axis(indices,order,axis=1)
top=[[ids[j] for j in row] for row in ranks]
assert all(len(set(row))==40 for row in top)
wanted=set(k for row in top for k in row)
texts={k:v for chunk in rows() for k,v in chunk if k in wanted}
tok,m=load(ce,BertForSequenceClassification)
@torch.inference_mode()
def rerank(q,row):
    b=tok([q]*40,[texts[k] for k in row],padding=True,truncation='only_second',max_length=256,return_tensors='pt').to(device)
    scores=m(**b).logits.float().cpu().numpy().reshape(40)
    assert np.isfinite(scores).all()
    return scores
z=[]
for j,((q,i),row) in enumerate(zip(sample,top)):
    z.append(rerank(q,row))
    if (j+1)%200==0:print('scored',j+1,flush=True)
np.savez('trace.npz',ids=np.asarray(top),query_ids=np.asarray([i for q,i in sample]),similarity=scores,logits=np.stack(z))
labels={i:{} for q,i in sample}
for i,k,g in db.execute("select query_id,product_id,esci_label from ex join sample_ids using(query_id) where split='train' and small_version=1").fetchall():
    assert g in 'ESCI' and labels[i].get(k,g)==g
    labels[i][k]=g
depths=[0,5,10,20,40]
records=[]
for j,((q,i),row) in enumerate(zip(sample,top)):
    l=labels[i]
    union=set()
    rec={'query_id':i,'known':len(l),'positive':int(any(g!='I' for g in l.values())),'known40':len(set(row)&l.keys())}
    for d in depths:
        idx=sorted(range(d),key=lambda a:-z[j][a])+list(range(d,40))
        shown={row[a] for a in idx[:10]}
        union.update(shown)
        rec['missing_'+str(d)]=len(shown-l.keys())
    rec.update(shown=len(union),missing=len(union-l.keys()))
    records.append(rec)
with open('coverage.csv','w') as f:
    writer=csv.DictWriter(f,fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
out={'device':device,'groups':len(groups),'products':n,'complete_by_depth':{str(d):sum(r['missing_'+str(d)]==0 for r in records) for d in depths},'complete':sum(r['missing']==0 for r in records),'eligible':sum(r['missing']==0 and r['positive'] for r in records),'known40':sum(r['known40'] for r in records),'shown':sum(r['shown'] for r in records),'missing':sum(r['missing'] for r in records),'weights':{x:digest(x+'/model.safetensors') for x in (bi,ce)}}
print(json.dumps(out,indent=2))
Path('../summary.json').write_text(json.dumps(out,indent=2))
