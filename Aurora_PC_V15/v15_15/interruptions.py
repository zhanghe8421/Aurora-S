"""Exercise early abort, unstable inputs and archive safeguards off-device."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_15.check import *
from v15_15.protocol import check_row

def run():
    cv.setNumThreads(1);src=Demo();s=Bench(source=src);paths=[]
    try:
        wait(lambda:s.view()[0],s);reject(lambda:s.begin('F01'));reject(lambda:duration('F08',30))
        for mode in ('USER_ABORT','STREAM_LOST'):
            wait(lambda:s.view()[0],s);s.select_box(s.view()[0],src.roi('F01'))
            wait(lambda:s.ready==10 and s.trio.check[0]=='READY',s)
            reject(lambda:s.begin('F09'))
            tr=s.begin('F01');wait(lambda:len(tr.rows)>=10,s)
            reject(s.clear);assert not s.operator_action('confirm')
            if mode=='USER_ABORT':end=s.advance(mode)
            else:
                src.hold=True;wait(lambda:not s.view()[0],s,limit=5);end=s.advance()
            assert end is tr and tr.meta['state']=='REVIEW' and tr.reason==mode,(tr.reason,mode)
            row=dict(tr.rows[0]);row[NEW+'_ts_ns']+=1;reject(lambda:check_row(row))
            row=dict(tr.rows[0]);row[NEW+'_state']='SEARCH';reject(lambda:check_row(row))
            assert tr.meta['persisted']==len(tr.rows)>0 and s.trio is None
            paths.append(str(tr.path.relative_to(ROOT)))
    finally:s.shutdown();s.worker.join(10)
    vids=SessionVideos(s.path);vids.scan();assert len(vids.finished)==2
    save(OUT/'interruptions.json',dict(hashes=versions(),paths=paths,simulated=True))
    print('PASS',paths)
if __name__=='__main__':
    with patch.object(device,'capture',side_effect=AssertionError('no capture')),patch.object(device,'bind',side_effect=AssertionError('no SDK')):run()
