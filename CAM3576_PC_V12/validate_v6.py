import hashlib,json,sys
from engine import HERE,DEMO,cv,np
from student import SOURCE,RUN,StudentV6
import onnxruntime as ort
sys.path.insert(0,str(SOURCE))
from infer_low import enhance

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def compare():
    m=StudentV6()
    rt=ort.InferenceSession(str(RUN/'udcp_v6.onnx'),providers=['CPUExecutionProvider'])
    hashes={k:sha(RUN/k) for k in ['last.pth','udcp_v6.onnx','udcp_v6.rknn']}
    assert hashes['udcp_v6.rknn']==sha(SOURCE.parents[2]/'Desktop/UDCP/udcp_v6.rknn')
    metrics=dict(device=str(m.dev),iteration=m.iteration,sha256=hashes,frames=[])
    for i in [1502,1552,1602,1652,1701]:
        bgr=cv.imdecode(np.fromfile(DEMO/f'BT-001__{i:06d}.jpg',np.uint8),cv.IMREAD_COLOR)
        x=m.prepare(bgr)
        residual=m.residual(x)
        other=rt.run(None,{rt.get_inputs()[0].name:x.transpose(2,0,1)[None]})[0][0].transpose(1,2,0)
        ref=enhance(m.model,bgr,m.dev)[0]
        out=m(bgr)
        diff=cv.absdiff(out,ref)
        stats=dict(frame=i,onnx_max_abs=float(abs(other-residual).max()),ref_max_abs=int(diff.max()),ref_mae=float(diff.mean()),change_mae=float(cv.absdiff(out,bgr).mean()))
        print(stats,flush=True)
        assert stats['onnx_max_abs']<.001 and stats['ref_max_abs']<=1 and stats['ref_mae']<.01 and stats['change_mae']>.1
        metrics['frames'].append(stats)
        if i==1502:
            pair=np.hstack([cv.resize(im,(960,540),interpolation=cv.INTER_AREA) for im in [bgr,out]])
            for offset,text in [(0,'RAW'),(960,'UDCP V6')]:
                cv.rectangle(pair,(offset,0),(offset+195,43),(34,28,18),-1)
                cv.putText(pair,text,(offset+12,30),0,.85,(205,242,237),2,cv.LINE_AA)
            cv.imencode('.png',pair)[1].tofile(HERE/'tests'/'comparison.png')
    (HERE/'tests'/'numeric.json').write_text(json.dumps(metrics,indent=2))
    print(m.dev,m.iteration)
if __name__=='__main__':compare()
