"""Capture the exact post-NMS input to ByteTrack and its detection-index links."""
import hashlib,json
from fusion import cv,np,engine,HERE,Fusion
from ultralytics.trackers.byte_tracker import BYTETracker
from common import load_tracker_cfg
import ultralytics

OUT=HERE/'results'/'v15_3'
RAW=OUT/'observations'
CFG=engine.ROOT/'src/tracker/bytetrack.yaml'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

class Recorder(BYTETracker):
    def update(self, results, img=None, feats=None):
        det=results.data.copy().tolist()
        assert all(len(d)==6 for d in det)
        out=super().update(results,img,feats)
        mapped={int(row[7]):int(row[4]) for row in out}
        assert len(mapped)==len(out) and all(abs(det[int(r[7])][4]-r[5])<1e-6 for r in out)
        pending={int(a.idx):int(a.track_id) for a in self.tracked_stracks if not a.is_activated and a.frame_id==self.frame_id}
        self.observation=dict(det=det,emitted=mapped,pending=pending,
            lost=[int(a.track_id) for a in self.lost_stracks if a.end_frame==self.frame_id-1],
            removed=[int(a.track_id) for a in self.removed_stracks if a.track_id not in self.seen_removed])
        self.seen_removed.update(self.observation['removed'])
        return out

def main():
    RAW.mkdir(exist_ok=True,parents=True)
    net=Fusion(25); weight=sha(engine.ROOT/'sim/weights/mft25_3ep_best.pt')
    try:
        for path in sorted((HERE/'cache').glob('*_color.npz')):
            with np.load(path) as d:
                meta=json.loads(str(d['meta'])); rows=json.loads(str(d['tracks'])); frames=d['frames']
            assert weight==meta['weight_sha256'] and len(rows)==len(frames)==200
            key,start=next((k,start) for k,(seq,start) in engine.SEQUENCES.items() if seq==meta['seq'])
            dest=RAW/(path.stem+'.json'); signature=dict(cache=sha(path),cfg=sha(CFG),version=ultralytics.__version__,weight=weight)
            if dest.exists() and json.loads(dest.read_text())['signature']==signature:continue
            net.reset(); net.tracker=Recorder(args=load_tracker_cfg(str(CFG)),frame_rate=25); net.tracker.seen_removed=set()
            obs=[]; max_error=0.
            for t,old in enumerate(rows):
                bgr=cv.resize(engine.fish_frame(key,meta['first']-start+t),(416,224),interpolation=cv.INTER_AREA)
                assert np.array_equal(cv.cvtColor(bgr,cv.COLOR_BGR2GRAY),frames[t]),(path,t,'source')
                new=net.detect(bgr)
                assert len(new)==len(old) and all(x[4]==y[4] and x[6]==y[6] for x,y in zip(new,old)),(path,t,'id drift')
                if new:max_error=max(max_error,float(np.max(np.abs(np.array(new)-np.array(old)))))
                assert max_error<1e-4,(path,t,max_error)
                obs.append(net.tracker.observation)
            payload=dict(signature=signature,meta=meta,max_error=max_error,frames=obs)
            tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(payload),encoding='utf8');tmp.replace(dest)
            print(dest.stem,'dets',sum(len(o['det']) for o in obs),'max delta',max_error,flush=True)
    finally:net.close()
if __name__=='__main__':main()
