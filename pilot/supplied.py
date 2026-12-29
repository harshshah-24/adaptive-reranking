"""Run from pilot/local. The test grades never enter the sample or index."""
import hashlib, json, time, csv, re, unicodedata
from pathlib import Path
import duckdb
def digest(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
for f,h in [('examples','4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a'),('products','25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265')]:
    assert digest(f+'.parquet')==h, f
def norm(x): return ' '.join(unicodedata.normalize('NFKC',x or '').split())
db=duckdb.connect(config={'memory_limit':'512MB','threads':1})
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
db.execute("""create temp table selected as select query_id,product_id,esci_label
from ex join sample_ids using(query_id) where split='train' and small_version=1""")
db.execute("""create temp table matches as select product_id,count(*) as matches
from 'products.parquet' where product_locale='us' and product_id in (select product_id from selected) group by product_id""")
rows=db.execute("""select query_id, count(*) n,count(distinct product_id) u,
count(*) filter(where esci_label in ('E','S','C','I') and matches=1) valid,
count(*) filter(where esci_label in ('E','S','C')) positive
from selected left join matches using(product_id) group by query_id order by query_id""").fetchall()
assert len(rows)==1000
def check(r):return r[1]==r[2]==r[3] and 0<r[1]
results=dict(method='US Task 1 supplied lists, training only, SHA256 seed 42',pool=len(groups),queries=len(rows),pairs=sum(r[1] for r in rows),complete=sum(check(r) for r in rows),eligible=sum(check(r) and r[4]>0 for r in rows),lengths={str(k):sum(r[1]==k for r in rows) for k in sorted(set(r[1] for r in rows))},within_cap=sum(check(r) and r[1]<=40 for r in rows),over_cap=sum(r[1]>40 for r in rows),distinct_depths=sum(r[1]>20 for r in rows))
print(results)
Path('../supplied_summary.json').write_text(json.dumps(results,indent=2)+'\n')
with open('supplied_counts.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['id','pairs','distinct','valid','positive'])
 w.writerows(rows)
