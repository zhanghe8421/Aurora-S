"""V15.7 robust motion and visual/depth decoupling for Aurora offline replay.

V15.6-B/C are kept unchanged.  The combined variant adds a robust pre-loss
anchor, a bounded motion-based search budget, and qualified visual-only
continuation when depth is temporarily unavailable or inconsistent.  A strong
and internally consistent conflicting depth observation is still rejected.
"""
from dataclasses import replace
from math import hypot
import numpy as np

from v15_6b.recovery import Recovery as Strict, Options, Estimate, robust_z
from v15_6c.recovery import Recovery as CRecovery


def options():
    return Options(multiscale=True, min_appearance_votes=3,
                   min_depth_votes=3, confirmations=4,
                   recovery_cooldown_s=.5)


class RobustMotionRecovery(CRecovery):
    """V15.6-C + robust historical motion and a trusted pre-loss anchor."""
    def select(self, ts_ns, gray, z, box):
        out = super().select(ts_ns, gray, z, box)
        self._trusted = (self.x, self.y, self.factor, self.z)
        self._visual_streak = 0
        return out

    def _update_trusted(self, estimate):
        if estimate.state != 'LOCK' or estimate.box is None:
            return
        x, y, _, _ = estimate.box
        if estimate.depth_m is not None or estimate.reason in ('verified', 'restored'):
            self._trusted = (x, y, self.factor, self.z)
            self._visual_streak = 0
            return
        # Do not let one 2-D frame move the search anchor.  A short consistent
        # run can become trusted without inventing a depth value.
        tx, ty, _, _ = self._trusted
        if hypot(x - tx, y - ty) <= max(3.0, .18 * min(self.w, self.h)):
            self._visual_streak += 1
            if self._visual_streak >= 3:
                self._trusted = (x, y, self.factor, self.z)
        else:
            self._visual_streak = 0

    def update(self, ts_ns, gray, z):
        e = super().update(ts_ns, gray, z)
        self._update_trusted(e)
        return e

    def _start_search(self, now):
        if self.lost is not None:
            return
        tx, ty, tf, _ = getattr(self, '_trusted', (self.x, self.y, self.factor, self.z))
        self.x, self.y = int(tx), int(ty)
        self.factor = tf
        self.lost = now
        self.budget = 2.
        h = list(self.history)
        if not self.opt.adaptive or len(h) < 6:
            return
        pts = np.asarray([(x + self.w / 2., y + self.h / 2.) for _, x, y, _ in h], dtype=float)
        t = np.asarray([u for u, _, _, _ in h], dtype=float) * 1e-9
        med = np.median(pts, axis=0)
        radial = np.linalg.norm(pts - med, axis=1)
        q80 = float(np.percentile(radial, 80))
        mad = float(np.median(np.abs(radial - np.median(radial))))
        dt = max(1e-6, float(t[-1] - t[0]))
        speed = float(np.percentile(np.linalg.norm(np.diff(pts, axis=0), axis=1) /
                                   np.maximum(1e-3, np.diff(t)), 75)) if len(pts) > 1 else 0.
        good = sum(z is not None for _, _, _, z in h) / len(h)
        # One bad final observation is an outlier, not target motion.  A
        # persistent displacement remains conservative and does not receive 6 s.
        settled = dt >= .30 and q80 <= 4.0 and mad <= 1.5 and speed <= 18.0
        self.budget = min(self.opt.max_search, 6.0 if settled and good >= .60
                          else 3.5 if dt >= .30 else 2.0)


class VisualDepthRecovery(RobustMotionRecovery):
    """V15.7 combined tracker with explicit visual-only identity output."""
    def _candidate_depth(self, candidate, z, elapsed):
        _, x, y, _, _, _, factor = candidate
        _, _, cores = self.bank[factor]
        values, consistent = [], []
        if z is None:
            return values, consistent
        for c in cores:
            k = c.image.shape[0]
            u, v = x + c.x, y + c.y
            if u < 0 or v < 0 or u + k > z.shape[1] or v + k > z.shape[0]:
                continue
            m = robust_z(z[v:v+k, u:u+k], self.opt)
            if m is None:
                continue
            values.append(m)
            projected = m + (self.anchor - c.initial_z) / factor
            if abs(projected - self.z) <= max(.035, .09 * self.z) + .006 * min(3., elapsed):
                consistent.append(projected)
        return values, consistent

    def _matches(self, gray, z, elapsed):
        self._visual_only_current = False
        candidates, reason = Strict._matches(self, gray, z, elapsed)
        if len(candidates) > 1 and self.opt.compete and candidates[0][0] - candidates[1][0] < .075:
            return candidates, 'ambiguous'
        # The C cooldown evidence accumulator is retained for depth-qualified
        # hypotheses.  Visual-only hypotheses are deliberately not counted as
        # depth-confirmed evidence during the blackout.
        if self.lost is not None and self.ts < self.cooldown_until and candidates:
            score, x, y, ap, dv, depth, factor = candidates[0]
            if ap >= self.opt.min_appearance_votes and dv >= self.opt.min_depth_votes and depth is not None:
                same = self.proposal is not None and hypot(x-self.proposal[0], y-self.proposal[1]) <= 3 and abs(factor-self.proposal[2]) <= .101
                self.hits = min(self.opt.confirmations-1, self.hits+1 if same else 1)
                self.proposal = (x, y, factor)
            else:
                self.hits = 0
                self.proposal = None
        if candidates or reason not in {'depth_conflict', 'depth_unconfirmed', 'scale_depth_conflict'}:
            return candidates, reason

        old = self.opt
        self.opt = replace(old, depth=False)
        try:
            visual, _ = Strict._matches(self, gray, z, elapsed)
        finally:
            self.opt = old
        safe = []
        tx, ty, _, _ = getattr(self, '_trusted', (self.x, self.y, self.factor, self.z))
        for c in visual:
            values, consistent = self._candidate_depth(c, z, elapsed)
            score, x, y, ap, _, _, factor = c
            # A measured, well-supported conflict remains a hard rejection.
            if len(values) >= self.opt.min_depth_votes and len(consistent) < self.opt.min_depth_votes:
                # A supported conflict is never allowed to create a new lock
                # during SEARCH.  It may only preserve an already-locked visual
                # identity for a transient depth fault, close to its trusted path.
                near_path = hypot(x - tx, y - ty) <= max(28., .85 * min(self.w, self.h))
                if self.lost is not None or score < .90 or not near_path:
                    continue
                c = (score, x, y, ap, 0, None, factor)
            elif len(consistent) >= self.opt.min_depth_votes:
                c = (score, x, y, ap, len(consistent), float(np.median(consistent)), factor)
            else:
                # No reliable depth: retain the visual identity but expose no
                # range to downstream control.
                c = (score, x, y, ap, 0, None, factor)
            safe.append(c)
        if not safe:
            return [], reason
        safe.sort(key=lambda c: -c[0])
        if len(safe) > 1 and self.opt.compete and safe[0][0] - safe[1][0] < .075:
            return safe, 'ambiguous'
        self._visual_only_current = safe[0][4] == 0
        return safe, 'visual_only' if self._visual_only_current else 'depth_recovered'

    def update(self, ts_ns, gray, z):
        """Strict update with an explicit visual-only recovery branch."""
        if self.state == 'IDLE':
            raise RuntimeError('select first')
        now = int(ts_ns)
        if now <= self.ts:
            raise ValueError('non-increasing time')
        if gray.shape != self.shape or (z is not None and z.shape != gray.shape):
            raise ValueError('shape changed')
        gap = (now - self.ts) * 1e-9
        self.ts = now
        if gap > .8:
            self.state = 'RESELECT'
        if self.state == 'RESELECT':
            return Estimate(self.state, 'gap' if gap > .8 else 'terminal', budget_s=self.budget)
        if gap > .25:
            self._start_search(now)
            self.proposal = None
            self.hits = 0
        elapsed = (now - self.lost) * 1e-9 if self.lost is not None else 0.
        if self.lost is not None and elapsed >= self.budget:
            self.state = 'RESELECT'
            return Estimate(self.state, 'timeout', budget_s=self.budget)
        cand, reason = self._matches(gray, z, elapsed)
        rival = cand[1][0] if len(cand) > 1 else None
        if not cand or (self.opt.compete and rival is not None and cand[0][0] - rival < .075):
            self._start_search(now)
            self.hits = 0
            self.proposal = None
            self.state = 'SEARCH'
            if self.lost is not None and reason in ('depth_conflict', 'depth_unconfirmed', 'scale_depth_conflict', 'ambiguous'):
                self.cooldown_until = now + int(self.opt.recovery_cooldown_s * 1e9)
            return Estimate(self.state, 'ambiguous' if cand else reason,
                            score=cand[0][0] if cand else 0., runner_up=rival, budget_s=self.budget)
        score, x, y, v, dv, depth, factor = cand[0]
        visual_only = reason == 'visual_only' or (dv == 0 and depth is None and self._visual_only_current)
        if self.lost is not None and now < self.cooldown_until:
            self.state = 'CONFIRM'
            return Estimate(self.state, 'cooldown', votes=v, depth_votes=dv,
                            score=score, runner_up=rival, confirmations=self.hits,
                            budget_s=self.budget)
        if self.lost is not None and v < self.opt.min_appearance_votes:
            self.cooldown_until = max(self.cooldown_until, now + int(self.opt.recovery_cooldown_s * 1e9))
            self.state = 'SEARCH'
            return Estimate(self.state, 'strict_vote_gate', votes=v, depth_votes=dv,
                            score=score, runner_up=rival, budget_s=self.budget)
        if self.lost is not None and dv < self.opt.min_depth_votes and not visual_only:
            self.cooldown_until = max(self.cooldown_until, now + int(self.opt.recovery_cooldown_s * 1e9))
            self.state = 'SEARCH'
            return Estimate(self.state, 'strict_vote_gate', votes=v, depth_votes=dv,
                            score=score, runner_up=rival, budget_s=self.budget)
        if self.lost is not None:
            self.hits = self.hits + 1 if self.proposal and hypot(x-self.proposal[0], y-self.proposal[1]) <= 3 and abs(factor-self.proposal[2]) <= .101 else 1
            self.proposal = (x, y, factor)
            if self.hits < self.opt.confirmations:
                self.state = 'CONFIRM'
                return Estimate(self.state, 'pending' if not visual_only else 'pending_2d',
                                votes=v, depth_votes=dv, score=score, runner_up=rival,
                                confirmations=self.hits, budget_s=self.budget)
        restored = self.lost is not None
        if restored:
            self.history.clear()
        self.state = 'LOCK'
        self.factor = factor
        self.x, self.y = x, y
        self.history.append((now, x, y, depth))
        if depth is not None and self.opt.depth:
            self.z = .85 * self.z + .15 * depth
        res = Estimate('LOCK', 'restored_2d' if restored and visual_only else
                       'restored' if restored else 'verified' if depth is not None else '2d_only',
                       (x, y, x + self.bank[factor][0], y + self.bank[factor][1]), depth,
                       v, dv, score, rival, self.hits, self.budget)
        self.lost = None
        self.proposal = None
        self.hits = 0
        self._update_trusted(res)
        return res


class DepthOnlyRecovery(VisualDepthRecovery):
    """Visual/depth decoupling with the original C search-budget logic."""
    def _start_search(self, now):
        # Strict baseline's adaptive budget is retained for this single-module
        # ablation; only visual/depth handling changes.
        return Strict._start_search(self, now)


class Recovery(RobustMotionRecovery):
    """V15.7 motion-only ablation (default class kept for compatibility)."""
    pass


def tracker(method='V15.7'):
    if method in ('MOTION', 'V15.7-M'):
        return RobustMotionRecovery(options())
    if method in ('DEPTH', 'V15.7-D'):
        return DepthOnlyRecovery(options())
    if method in ('V15.7', 'COMBINED'):
        return VisualDepthRecovery(options())
    if method == 'C':
        return CRecovery(options())
    if method == 'B':
        return Strict(options())
    raise ValueError(method)

