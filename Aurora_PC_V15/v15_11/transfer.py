"""Additional historical ROI checks: all positive returns, not only large selections."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_11.evaluate import inputs,job,variants,store,ProcessPoolExecutor,Counter,BASE,NEW,records,OUT

def main():
    src=inputs();vs=[v for v in variants(src[-1]) if v[1]==2]
    jobs=[(s,vs) for s in src if s['batch']=='history' and s['group']=='return']
    with ProcessPoolExecutor(max_workers=5) as pool:rows=[r for a,b in pool.map(job,jobs) for r in a if r['method'] in (BASE,NEW)]
    store('transfer',rows);print(Counter((r['method'],r['status']) for r in rows));print([(a['key'],a['variant'],a['status'],b['status'],b.get('action')) for a,b in zip(rows[::2],rows[1::2]) if a['status']!=b['status'] and b.get('action')]);print('historical D04',[(r['variant'],r['method'],r['status'],r.get('ref_can')) for r in rows if r['key']=='D04'])
if __name__=='__main__':main()
