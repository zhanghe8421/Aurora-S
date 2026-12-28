# V15.7 offline development

V15.7 is isolated from V15.6-B/C and adds:

1. Robust pre-loss motion classification: center-based median/MAD and robust speed, so one bad final observation cannot shorten a steady-target search from 6 s to 3.5 s.
2. A frozen trusted search anchor: one 2-D outlier cannot move the search origin; three consistent 2-D frames may update it without inventing depth.
3. Visual/depth decoupling: a transient invalid depth frame may preserve visual identity, but no distance is emitted. A supported depth conflict is rejected during SEARCH.

Offline evidence:

- 8 real Aurora S trials, 2,425 frames, C01 -> C02 -> C04 -> C05 in two rounds.
- B/C replay reproduced every recorded state: 16/16 trial-method pairs exact.
- Combined V15.7: 4/4 positive trials ended LOCK; negative C04/C05 trials had 0/4 reacquisition events.
- These are scene-level replay results, not framewise identity ground truth. No IDF1 claim is made.
- Synthetic 3 s delayed return passed; 7 s return timed out to RESELECT; far-depth clone was rejected; identical same-depth replacement remains an intentional known limitation.

Run:

    .\run.ps1 -script 'v15_7/evaluate.py'
    .\run.ps1 -script 'v15_7/stress.py'
