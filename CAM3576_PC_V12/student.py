"""UDCP V6: read-only source and original student checkpoint, no RKNN emulation."""
from pathlib import Path
import importlib.util, os
import cv2 as cv
import numpy as np

SOURCE = Path(os.environ.get('UDCP_SOURCE', Path(__file__).resolve().parents[1] / 'udcp'))
RUN = SOURCE/'runs'/'udcp_v6'

class StudentV6:
    def __init__(self):
        import torch
        self.torch = torch
        self.dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        spec = importlib.util.spec_from_file_location('udcp_student', SOURCE/'student_net_low.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.model = module.StudentLowRes()
        ck = torch.load(RUN/'last.pth', map_location='cpu', weights_only=True)
        self.iteration = int(ck['iter'])
        self.model.load_state_dict(ck['net'],strict=True)
        self.model.eval().to(self.dev)

    @staticmethod
    def prepare(bgr):
        low = cv.resize(bgr,(480,272),interpolation=cv.INTER_AREA)
        return cv.cvtColor(low,cv.COLOR_BGR2RGB).astype(np.float32)/255.

    def residual(self,rgb):
        with self.torch.inference_mode():
            x = self.torch.from_numpy(rgb.transpose(2,0,1))[None].to(self.dev)
            return self.model(x)[0].permute(1,2,0).cpu().numpy()

    @staticmethod
    def restore(bgr,r):
        # Convert channels while small. Bias offsets saturate_cast rounding vs numpy truncation.
        delta = cv.resize(cv.cvtColor(r,cv.COLOR_RGB2BGR),bgr.shape[1::-1],interpolation=cv.INTER_LINEAR)
        return cv.addWeighted(bgr,1.,delta,255.,-.49999,dtype=cv.CV_8U)

    def compact(self, low, resident=False):
        # Transfer uint8 RGB, normalize on device. Copy back only the small residual.
        t = self.torch
        with t.inference_mode():
            x=t.from_numpy(low).to(self.dev).float().div_(255.).permute(2,0,1)[None]
            out=self.model(x)
            if resident:
                return out.flip(1)
            return out[0].permute(1,2,0).contiguous().cpu().numpy()

    def rebuild_gpu(self, raw, r, delta):
        t=self.torch
        with t.inference_mode():
            if r is not None:
                up=t.nn.functional.interpolate(r,size=raw.shape[:2],mode='bilinear',align_corners=False)
                delta=up[0].permute(1,2,0).contiguous().mul_(255.)
            out=t.from_numpy(raw).to(self.dev).add(delta).clamp_(0,255).byte()
            return out.cpu().numpy(),delta

    def __call__(self,bgr):
        return self.restore(bgr,self.residual(self.prepare(bgr)))
