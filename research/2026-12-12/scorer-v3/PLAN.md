# Scorer v3: plan and pre-registered gates

Written 2026-12-12, 21:30, before any v3 or n4 head was trained and before any FMA or D3 score of any scorer existed.
The user approved it on 2026-12-12 at about 20:10 ("照計畫跑", push to main). Code: `tools/scorer_v3.py`, `tools/score_cuts.py`.
No one's answers are read: no pilot, pick sheet or listening-test answer. The frozen v1 picks of the listening test are not touched.

## Why

1. The teammates tested the **12/05 pilot** from GitHub (12f0b71). Its only negatives are a skip and half a beat, so they asked for
   repaint-like faults: key clash, tempo drift, level step, timbre. v1 (12/07, the listening-test scorer) already has key (f_key, 1-6
   semitones), tempo (f_tempo, 5-12 %), beat (f_off, a_half, a_beats) and level (d_loud, 3-8 dB) faults, but only *inside one recording*,
   and it was never pushed.
2. v1 also learned "the same recording goes on" (b_same_era, c_cross_era), so on the project's seams, which all join two recordings, it
   rewards A for sounding like B (C2a rho .24 with Module 3's tone-balance RRI). Module 3 counts that as era leakage; the teammates' guide
   (`data/local/fma_era_20261212/MODULE1_GUIDE.md`) also says the critic must not push A toward B's era (its G6).
3. v2 (morning of 12/12) only deleted those rows: half of the preference went, harmony between recordings did not improve, a_beats got worse.

## What is trained

| Scorer | Rows | Purpose |
|---|---|---|
| v1 | frozen (key_tempo_20261207) | listening-test scorer, reference |
| v2 | v1's rows without b_same_era, c_cross_era | morning run, reference |
| **v3** | v2's rows **plus partner rows** for the train and valid anchors | the proposal |
| n4 | v1's rows without c_cross_era (b_same_era kept) | the guide's N4 ("different song, same era" as a negative) |

Partner rows (`scorer_v3.py partners`): for each anchor and each of its two partners (b: same era, c: other era; other group, tempo within
6 %, most like chroma, same kind of point and beat phase), the anchor's left side moved as in key_tempo_seams, the partner stretched to the
anchor's beat and moved alike, at the level of the anchor's own continuation:
`partner_moved` good; `partner_key` (moved the other way in pitch, kept only if the chroma match drops), `partner_tempo` (the other way in
tempo), `partner_off` (1/4-3/4 beat late) bad. Clean and aged views as v1. Both seams of every contrast join the same two recordings.
Recipe otherwise v1's: three systems (joint_attention, joint_mlp, apart_attention) x seeds 7/17/27, epoch chosen on the valid split by the
mean family AUC over the kinds trained on. Ensemble: mean of the systems, each the mean of its seeds in SDs of R_cal (v1's valid rows of the
within-recording kinds, both views), as v2; frozen v1 keeps its own scaling. No beat rule inside the network score.

## Test data (never trained or tuned on)

- **FMA era set, test split** (the teammates' download, artist-disjoint, three eras, `d3_exclude` rows dropped): one anchor per clip,
  clean view, every kind of v1 plus partner kinds with a partner from another era; each seam also "levelled" (right side at the left's RMS).
- **D3** (24 songs x M0 / M1 / M8 x 5): the teammates' cuts (`m1_d3.py`): AB (real seam), A_int (natural cut inside A), B_int, BA, plus AB
  with B's side at A's level (AB_lm). Their seam_z and seam_dB at each cut. A-B tone-balance distance (LTAS, third octaves).
- **Music4All test split** (v1's test anchors and the frozen controls of v2): descriptive.
- **Our listening batch**: 256 modern takes (C2a) and their EQ renders toward / away from B with the level features of the unprocessed take (C2b).

## Gates (point estimates; every number is reported even when a gate fails)

| Gate | Data | Pass if |
|---|---|---|
| T1 faults (guide G1) | FMA test | f_key, f_tempo, f_off, d_loud >= .80; a_beats, a_half, partner_key, partner_tempo, partner_off >= .70; and the Music4All-test macro over v1's 8 within-recording kinds >= v1's - .03 |
| T2 era-fair (G3) | FMA test | per-era macro over the 6 within-recording T1 kinds within .05 of each other; natural seams of any two eras outscore each other .40-.60 |
| T3 natural cuts (G4) | D3 | A_int > AB: M0 >= .75, M1 >= .55; M1 > M0 at AB > .50, and also with B at A's level (AB_lm) |
| T4 no push toward B (G6 proxy) | D3, batch | D3 within song x method Spearman(score, closeness of A's tone balance to B) |mean| < .20; batch C2a mean rho < .20; batch EQ toward-B win rate <= .60 |
| T5 no shortcut (G2) | FMA test | artifact-only logistic macro over the 9 T1 kinds <= .60; scorer macro >= low-only logistic + .05; levelled seams lose <= .03 of the macro (d_loud left out) |

AUC per kind: bad seams against the good seams of the same anchors (natural; natural_moved for f_ kinds; partner_moved of the same partner
for partner kinds), ties half. The logistic baselines are fit on v1's train rows (within-recording kinds, both views).

**Decision.** v3 becomes the default of `score_cuts.py` (the teammates' interface) if it passes T1-T5. Otherwise the default is the scorer
that passes the most gates (ties: FMA T1 macro), and every failure is written down. v1 stays the listening-test scorer either way.
seam_z and seam_dB get the T3 and T4 numbers too (they are what Modules 2 and 3 gate on now).

## Not in this round

The guide's G5 (agreement with listeners on the m2a pool) needs the server's audio and a listening test; FMA training (the guide's step 1)
needs the server or more disk. Timbre mismatch is not a training negative: it is where Module 2 (fit the join) and Module 3 (no era leak)
disagree, so it stays a separate, transparent number (seam_z, seam_dB) for the team to weigh.
