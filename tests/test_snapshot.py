"""Offline snapshot checks. No device, GUI window, weights or recordings needed."""
import csv
import hashlib
from pathlib import Path
import sys
import unittest

import numpy as np

APP = Path(__file__).resolve().parents[1] / 'Aurora_PC_V15'
sys.path.insert(0, str(APP))
from v15_17.smart import Smart


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


class Snapshot(unittest.TestCase):
    def test_frozen_files(self):
        manifests = list((APP / 'results').rglob('versions.csv'))
        self.assertGreaterEqual(len(manifests), 9)
        for manifest in manifests:
            for row in rows(manifest):
                path = APP / row['file'].replace('\\', '/')
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                                 row['sha256'], str(path))

    def test_workbench(self):
        from v15_15.protocol import versions
        self.assertIn('v15_15_console.py', versions())

    def test_saved_metrics(self):
        results = APP / 'results'
        data = rows(results / 'v15_17/results.csv')
        box = [r for r in data if r['variant'] == 'box']
        self.assertEqual((len({r['trial'] for r in box}), sum(int(r['n']) for r in box)),
                         (54, 18604))
        for mode, accepted, sustained in [('click', 51, 18), ('box', 54, 21)]:
            group = [r for r in data if r['variant'] == mode]
            self.assertEqual((len(group), sum(r['status'] != 'INVALID' for r in group)),
                             (54, accepted))
            returns = [r for r in group if r['group'] == 'return']
            self.assertEqual((len(returns), sum(r['status'] == 'CONTINUOUS' for r in returns)),
                             (25, sustained))
        points = [r for r in data if r['batch'] == 'F' and
                  (r['variant'] == 'click' or r['variant'].startswith('point_'))]
        self.assertEqual((len(points), sum(r['status'] != 'INVALID' for r in points)),
                         (108, 105))
        old = {(r['trial'], r['variant']): r for r in rows(results / 'v15_16/stress.csv')
               if r['method'] == 'V15.16' and r['status'] != 'INVALID'}
        pairs = [(old[r['trial'], r['variant']], r) for r in data
                 if r['key'] in ('F04', 'F06', 'F07', 'F11') and
                 (r['trial'], r['variant']) in old]
        self.assertEqual(len(pairs), 46)
        self.assertEqual(sum(int(a['locked']) for a, _ in pairs), 6652)
        self.assertEqual(sum(int(b['action_n']) for _, b in pairs), 7740)
        self.assertTrue(all(b['locked'] == b['action_n'] for _, b in pairs))


class Preview(unittest.TestCase):
    def setUp(self):
        self.gray = np.zeros((224, 416), dtype=np.uint8)
        self.depth = np.zeros(self.gray.shape, dtype=np.float32)
        self.gray[93:131, 189:227] = np.random.default_rng(17).integers(
            0, 256, (38, 38), dtype=np.uint8)
        self.depth[93:131, 189:227] = 0.4
        self.tracker = Smart()

    def test_selection(self):
        for request in [(208, 112), (184, 88, 232, 136)]:
            self.tracker.select(0, self.gray, self.depth, request)
            for frame in range(1, 13):
                out = self.tracker.update(frame * 70_000_000, self.gray, self.depth)
                if frame < 10:
                    self.assertEqual(out.state, 'PREVIEW')
                    self.assertIsNone(out.box)
                    self.assertIsNone(out.depth_m)
                else:
                    self.assertEqual(out.state, 'LOCK')
                    self.assertAlmostEqual(out.depth_m, 0.4, places=3)

    def test_rejection(self):
        point = (208, 112)
        with self.assertRaisesRegex(ValueError, 'invalid_click_depth'):
            self.tracker.select(0, self.gray, self.depth * 0, point)
        self.tracker.select(0, self.gray, self.depth, point)
        out = self.tracker.update(500_000_000, self.gray, self.depth)
        self.assertEqual(out.state, 'RESELECT')
        self.assertIsNone(out.depth_m)


if __name__ == '__main__':
    unittest.main()
