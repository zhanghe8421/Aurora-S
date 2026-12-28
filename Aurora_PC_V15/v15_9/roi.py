"""D04 matched crops and controlled center offsets. Runtime failure is counted."""
from records import ROOT
from v15_9.evaluate import run_one,save_all,ProcessPoolExecutor,sources,OUT,rows

def main():
    s=next(t for t in sources() if t['key']=='D04');jobs=[]
    for r in rows(OUT.parent/'v15_8/D_round1_164326/counterfactual.csv'):
        if r['case']=='D04':
            import ast
            jobs.append((s,ast.literal_eval(r['roi']),'size',('V15.8','V15.9')))
    for dx in (-4,0,4):
        for dy in (-4,0,4):
            if dx or dy:jobs.append((s,[211+dx,41+dy,254+dx,82+dy],'offset',('V15.8','V15.9')))
    sm=[];ep=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for aa,_,ee in pool.map(run_one,jobs):
            sm.extend(aa);ep.extend([dict(**v,roi=aa[0]['roi']) for v in ee]);print(aa[0]['roi'],[(q.get('inner'),q.get('restores'),q.get('tail_n'),q.get('post_can'),q.get('early'),q.get('reloss')) for q in aa])
    save_all('roi.csv',sm);save_all('roi_episodes.csv',ep)
if __name__=='__main__':main()
