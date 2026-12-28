"""Live Aurora shadow session: V15.6-C and V15.7 share identical frames.
The session never sends a control command to a gimbal or robot.
"""
import cv2 as cv
from v15_6c.session import GuidedSession, CASES, overlap
from v15_6c.recovery import tracker as base_tracker
from v15_7.recovery import tracker as v157_tracker
from v15_5d.stabilizer import Stabilizer

class ShadowSession(GuidedSession):
    def select_box(self, a, epoch, roi):
        with self.cv:
            if self.active or epoch != self.epoch or self.stop.is_set():
                raise RuntimeError('selection is busy or stream has stopped')
            g = cv.cvtColor(a.raw, cv.COLOR_BGR2GRAY)
            # B is retained for archive compatibility; the visible comparison
            # is C (V15.6-C) versus V15.7. All models receive the same frame.
            models = {'B': base_tracker('B'), 'C': base_tracker('C'), 'V15.7': v157_tracker('V15.7')}
            for model in models.values():
                model.select(a.ts, g, a.preview_depth, roi)
            self.generation += 1
            self.models = models
            self.roi = tuple(roi)
            self.epoch_seen = epoch
            self.ready = 0
            self.initial = dict(ts_ns=a.ts, bgr=a.raw, z_m=a.preview_depth)
            self.zfilters = {k: Stabilizer('D7') for k in models}
            x, y, r, b = roi
            self.ref = g[y:b, x:r].copy()
            super().change(self.cfg, ('select', a, self.roi, epoch))
