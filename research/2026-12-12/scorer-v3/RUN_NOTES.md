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
- The check scripts are in `checks/` (`verify_v3.py`, `cli_check.py`, `pretest_cli.py`, `sides_only_check.py`, `sides_cli_check.py`, `beat_sides_check.py`; the first
  argument is
  the module1-gpu folder or the output folder, see each docstring). They read local outputs that are not on GitHub.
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

## Outside review (Codex, 22:05-22:11)

A fresh Codex thread (read-only, a redacted packet: code, plan, results, notes; no audio, no answers, no picks) scored the work 7.90/10,
REVISE, keep the mechanism. It recomputed the gate decisions from `evaluation.json` and agreed with all of them and with the default.
Summary and what was done about each point: `refine-logs/round-1-review.md`.

Round 2 (22:28-22:29), on the corrected documents and the new CLI flag, stopped after about a minute on the workspace's spend cap,
before any finding: REVIEW_UNAVAILABLE (`refine-logs/round-2-review.md`), not retried, no other reviewer.

**Round 2, rerun with the owner's go-ahead (2026-12-13 06:25-06:30):**
- **Packet:** the same, plus the paired challenge and the G1-G6 table. **Score:** 7.95 / 10, REVISE, keep the mechanism; Validation
  Focus 6 → 7.
- **Confirmed:** every gate decision and the default, the `--sides-only` computation, the unchanged default mode, the beat summary,
  and the challenge code and its primary reading.
- **Asked for:** narrower wording, not new experiments:
  - not only a right-side cue, rather than side-invariant;
  - 12 s clips as an exploratory diagnostic;
  - the beat gate tied to 8 s a side;
  - honest G1-G6 rows;
  - the checker's real scope;
  - the same scorer and the same mode.
- **Done:** all of it, plus a wider checker and a `mode` column. Details: `refine-logs/round-2b-review.md`.

## Deviations and corrections found after the evaluation

1. **D3's level-matched baselines are copies (withdrawn).** `d3` scores the level-matched cuts (AB_lm) with the networks on the
   rescaled audio, but gives them the AB row's `seam_z` and `seam_dB`. So `d3.neg_seam_z.M1_over_M0_AB_lm` and
   `d3.neg_seam_dB.M1_over_M0_AB_lm` in `evaluation.json` equal the raw AB numbers by construction and are withdrawn. The networks' AB_lm
   numbers, T3 and the default do not use them. `evaluation.json` is kept as the evaluation wrote it.
2. **FMA kinds.** `PLAN.md` says the FMA set has every kind of v1. It has the natural seams, the eight within-recording fault kinds and
   the partner kinds, but not `b_same_era` and `c_cross_era` (another recording as a bad seam). Neither enters a gate.
3. **Beat-rule rounding.** `d3` stores `rhythm_break` rounded to .01 and `evaluate` thresholds the stored value at 2; `score_cuts.py`
   and `score_seams.final` threshold the raw value. They can differ only for a raw value in (2, 2.005); no stored D3 AB value lies
   within .01 of 2, so no beat-rule decision differs.
4. **AUC wording.** Every per-kind number (`families`, inherited from v1) is a pooled AUC: all eligible good seams against all bad
   seams of the kind (on Music4All both renders together; FMA has the clean render only). `PLAN.md`'s wording at line 55 reads like
   matched pairs; the gates use the pooled numbers, as v1's gates did.
5. **Training data description.** `MODULE1_SCORER.md` said "1,152 recordings, all eras". The anchors are 768 train / 128 valid / 256
   test, in the cells 1960s-1990s and 2010s (no 2000s cell, `tools/cross_era_training.py` QUOTAS). Corrected there.
6. **Wording.** `MODULE1_SCORER.md` and `EXPERIMENT_RESULTS.md` corrected as the review asked: v3 is the only scorer to pass the full
   T3 and T4 gates (v2 passes T4 and the natural-cut part of T3); n4 is an ablation inside v1's recipe inspired by the guide's N4, not
   the guide; the listening batch is not fresh data (it informed the v2 analysis); the T1 failures listed per scorer (v1's skipped
   beats .708 pass; v1, v2 and n4 fail the tempo jump); the claim that `seam_z` prefers M1 because of timbre closeness withdrawn
   (its D3 tone rho is .09 [-.03, .22]); intervals exist for D3 and the batch only.

## Changes after the freeze

- **`tools/score_cuts.py --sides-only`** (about 22:14, after the review). The review found that the 12 s m2a clips of the guide
  (seams at 4 and 8 s) are skipped, because the default mode needs 8 s a side. The new flag scores every cut of a run from its two 4 s
  sides alone, the path `score_seams.rendered` already takes for music without a steady beat. The frozen file's sha256 starts
  `4d5afdfb3ebc` (`results/freeze.json`); the new one, with the same LF line endings, starts `94f9751ff840`. The default mode is
  unchanged: the CLI check, rerun with the new file, gives the same differences (`results/cli_check_after_fix.out`: D3 v3 .0002, v1
  .0003; batch v1 < .00005). Later the docstring's example seam moved from 4 s to 12 s (text only). `results/freeze_check.out` was run
  before these changes.
- **Sides-only agreement on D3** (`results/sides_only_check.out`, cached frames, low features from the two sides only): v1 Spearman
  with the full context .985, same top take in 89 % of the 72 song x method groups, T3 numbers nearly unchanged; v3 Spearman .934, same
  top take in 63 %, natural cut > real seam M0 .85 / M1 .89, M1 > M0 .458 / .450 level-matched (T3 would fail in this mode).
  The CLI itself, run with `--sides-only` on the 360 AB cuts, writes the same scores as this cached computation (max |difference|
  .0002 v3, .0003 v1, Spearman 1.0, none skipped: `results/sides_cli_check.out`).
- **Beat rule with 4 s a side** (`results/beat_sides_check.out`, `checks/beat_sides_check.py`): the strict beat rule on D3's AB and
  A_int cuts read with 8 s and with 4 s a side. The 8 s pass rates reproduce the evaluation (AB M0 .142, M1 .508, M8 .592). With 4 s
  the decision changes for 14-25 % of the cuts of each group, both ways: A_int passes less often (M0 .825 to .742, M1 .717 to .642,
  M8 .767 to .717), AB M0 more often (.142 to .217), AB M1 and M8 a little less (.483, .542). An earlier draft of `MODULE1_SCORER.md`
  called it a stricter gate (from `score_seams.py`'s note on real music); corrected to noisier.
- **Smoke test** (`results/m2a_smoke.out`): 3 D3 files cut to 12 s with seams at 4 and 8 s. The default mode skips all 6 cuts with the note "needs 8 s of audio
  on each side of the seam (or use --sides-only)"; `--sides-only --beat --also v1` scores all 6 with finite values.
- **`mode` column** (2026-12-13, after the round-2 review). `score_cuts.py` writes `mode` (full or sides-only) on every row. Its docstring
  now calls the score a learned seam score, not a calibrated naturalness rating, and says to compare one scorer in one mode. The
  sha256 starts `dc80c2e5fec8`. Both CLI checks rerun with the new file give the same differences as before:
  - default mode (`results/cli_check_mode_column.out`): D3 v3 .0002, v1 .0003; batch v1 .0000;
  - `--sides-only` (`results/sides_cli_check_mode_column.out`): v3 .0002, v1 .0003; none skipped.
- **Picks, described only**: with the listening test's rule (beat rule first, then the highest score), v3 would pick a different take
  than v1 at 14 of the 32 seams and v2 at 6; the same code with v1 reproduces all 32 frozen picks. The listening test still tests v1's
  picks; no pick changed.

## Paired partner challenge (after the review, with the owner's go-ahead, 12/12 23:46-23:51)

- **What:** the review's suggested check: frozen heads, valid split only, fault side counterbalanced, processing and levels balanced.
  Plan (written before the run) and result: `CHALLENGE.md`. Code: `tools/paired_challenge.py`. Summary: `results/challenge.json`.
  Owner's check: `checks/challenge_check.py` → `results/challenge_check.out`.
- **Result:** primary v3 − v1 on the left side, full input: +.084 [.047, .123], reading "survives".
  - v3 wins .810 on the right and .802 on the left; v1 .734 and .718.
  - The difference holds with the level features clamped, with 4 s a side (+.064 [.021, .109]), under every key-filter rule, and with
    same-era and other-era partners.
- **Checks:**
  - G and the right-side faults reproduce v3's valid rows: 876 rows, identical low features, scores within .0005 (max .00041).
  - Every win rate, macro and difference to v1 in all five tables (key rules both, own and all; same-era and other-era partners) is
    recounted from the stored scores.
  - Primary interval redone with another seed and 4,000 draws: [.047, .124].
  - The CLI's `network_score` gives the stored scores on all 1,680 rows, for v1 and v3 and all three inputs, with the clamped features
    rebuilt in the checker.
  - The first version of the check, before the round-2 review, recounted only the primary table and scored only the 240 G rows.
- Nothing was trained or changed; no test rows; no answers.

## Not done (as planned)

The guide's G5 (listener agreement on the m2a pool) and FMA training. Timbre mismatch is not a training negative.
