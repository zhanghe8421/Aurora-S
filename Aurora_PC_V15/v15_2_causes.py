"""Explain wrong guard suggestions with same-frame GT; no use by the ranker."""
from collections import Counter
import evaluate
from v15_2_eval import OUT, HERE, read, save
from v15_2_shadow import overlap


def main():
    audits=[]
    pairs=read(OUT/'paired_episodes.csv')
    for group,pattern in [('main','*[0-9]_next_color.npz'),('earlier','*[0-9]_color.npz')]:
        for f in sorted((HERE/'cache').glob(pattern)):
            sequence=f.stem.split('_')[0]
            _,rows,gt,links=evaluate.load(f)
            for x in pairs:
                if x['split']!=group or x['seq']!=sequence or x['guard']!='wrong': continue
                t=int(x['guard_t']);target=int(x['target']);chosen=int(x['guard_id'])
                assert target in gt[t] and links[t][chosen]!=target
                ious=[(overlap(gt[t][target],r),r[4]) for r in rows[t]]
                best,track=max(ious)
                ids=[i for i,y in links[t].items() if y==target]
                why=('below_iou' if best<.5 else 'one_to_one' if not ids else 'available')
                assert bool(ids)==bool(int(x['guard_target_present']))
                audits.append(dict(split=group,seq=sequence,s=x['s'],target=target,t=t,
                                   source=int(f.stem.split('_')[1])+t,chosen=chosen,chosen_gt=links[t][chosen],
                                   best_iou=round(best,5),best_track=track,original_track=ids[0] if ids else None,
                                   prior_lock=x['prior_lock'],reason=why,follow=x['guard_follow']))
    assert len(audits)==sum(x['guard']=='wrong' for x in pairs)
    save('wrong_causes',audits)
    print(Counter((x['split'],x['reason']) for x in audits))
    print('unique by sequence frame target and suggested track',len({(r['seq'],r['source'],r['target'],r['chosen']) for r in audits}))

if __name__=='__main__':main()
