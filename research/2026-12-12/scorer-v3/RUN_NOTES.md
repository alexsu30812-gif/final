# Scorer v3: run notes (2026-12-12, evening)

What was run, in order, and every deviation from `PLAN.md`. Times are local (UTC+8).

## Order

1. `PLAN.md` saved 21:21:13 (file time), while the partner rows were being built. Its header says "21:30"; the gates were not changed
   after the file time. The first training process (step 4) started at about 21:23:30, after the partner build ended (21:23:25).
2. `scorer_v3.py partners`: partner rows for the train and valid anchors (444 s). Checks: the valid c-partner rows in the clean view equal
   the frozen controls of v2 (`identity_blind_20261212/controls`) on 438 rows, largest low-feature gap 0.0; the key_tempo draw of every
   anchor is reproduced (asserted).
3. `scorer_v3.py check_families`: the extended `families` equals `generator_faults.families` on v1's 2,512 valid rows (10 kinds).
4. `train v3` (first attempt) stopped with a MemoryError while loading the joint frame bank (14.4 GB, on the CPU because it exceeds
   11.5 GB), because the FMA build (16 workers) and n4's training were running at the same time. Nothing from it was used; v3 was trained
   again from the start after n4 and the FMA build had finished.
5. `train n4` (21:23-21:40) ran next to the FMA test build (`fma`, 21:23-21:43); then the D3 build (`d3`, 21:43-21:46) ran next to
   `train v3` (21:43-21:56). Both trainings wrote 9 heads, `report.json` (valid-split AUCs) and `valid_logits.json`; neither scored any
   test row before the freeze (v1's and v2's listening-batch scores existed already; item 7 recomputed 24 of v1's).
6. One edit to `evaluate` before the freeze and before any test score existed: an A_int-against-AB pair now needs both cuts to exist
   (a D3 file whose A_int exists always has AB, so no number changes; it only removes a possible KeyError).
7. Before the freeze, `score_cuts.py` was tried with v1's heads (copied to a scratch folder as `export` copies them) on 24 of the
   listening batch's modern takes: its score equals the frozen batch score (max |difference| < .00005) and `--beat` agrees with the
   frozen beat rule on 24 of 24 (rhythm_break within .005).
8. `freeze` (21:56:34, 54 files: 36 heads, the calibration, the four seam tables, 12 code files and `PLAN.md`), then `evaluate` once
   (21:56-21:59, exit 0), then `export` (v1 and v3 to `models/`, `models/default.txt` = v3 by the plan's tie rule).

## Checks after the evaluation (outputs in `results/`)

- `verify_v3.out`: a separate script (brute-force AUCs, scipy Spearman, the D3 pairs re-derived from row ids) recomputes every per-kind
  AUC, macro, era number, D3 and batch number and every gate from the per-row scores: no difference above 2e-4, all gates equal. Only
  T5's two logistic baselines are taken from `evaluation.json` rather than refit.
- `cli_check.out`: `tools/score_cuts.py`, run on the exported heads, against the evaluation's cached-frame scores: D3 AB cuts, v3 and
  v1, max |difference| .0002 and .0003 (Spearman 1.0, 360 cuts); the 256 modern batch takes, v1, max |difference| < .00005.
- `freeze_check.out`: none of the 54 frozen files changed after the freeze; the exported heads are byte-identical to the frozen heads.
- Per-row scores (`outputs/scorer_v3_20261212/scores.json`) stay local: the listening batch's per-take scores would show the frozen picks
  of the listening test before it runs.

## Data

- FMA test split: 636 rows after `d3_exclude`; 13 clips rejected while decoding or beat tracking, 26 more when the seams were cut
  (16 too little context, 10 beat estimates rejected by the stretcher's checks): 597 anchors (pre2000 178, 2000s 203, 2010s 216), 595 of
  them with a partner from another era and artist within 6 % tempo; partner_key kept for 458 (only where it lowers the chroma match).
  Counts in `fma_test/report.json`. The build took 1,189 s (it shared the GPU with n4's training).
- D3: every file in `seams.json` (24 songs x M0 / M1 / M8 x 5 = 360 files, 150 s). AB, A_int and AB_lm exist for all 120 files of
  each method; BA and B_int for 85 (BA needs 8 s after B, B_int a beat 8 s inside B); BA and B_int are in no gate. All 1,590 rows have
  finite features; every AB cut has its beat-rule value.

## Not done (as planned)

The guide's G5 (listener agreement on the m2a pool) and FMA training. Timbre mismatch is not a training negative.
