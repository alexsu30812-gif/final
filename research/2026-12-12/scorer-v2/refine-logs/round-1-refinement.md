# Round 1 Refinement

## Problem Anchor
- Bottom-line problem: Module 1 must rank candidate new parts A (8 seeds per seam) by how well they join an old chorus B, for a
  project in which every seam joins two different recordings (generated modern R&B A, original 1980-1999 B), and in which the team
  defines success as: A joins B musically (beat grid, tempo, key/harmony, phrase position, no gaps or level jumps) while A keeps
  its modern production (Module 3: production RRI <= 0, era shift ~ 0) and does not copy B.
- Must-solve bottleneck: the frozen scorer v1 was trained to separate a recording's own continuation from other recordings, so it
  measures "same recording / same band" more than musical fit. Between two other recordings it ignores harmony (harmony test .53,
  chroma alone .80); on the real batch it prefers takes that sound like B (within-seam rho with Module 3's LTAS RRI +.22; v1 picks
  more B-like than the other takes in 27/32 seams; own-style takes beat modern ones in 27/29 beat-passing seams). Best-of-N with
  v1 therefore pulls toward the era leak that Module 3 penalizes, and blind to the harmony that both modules want.
- Non-goals: training or changing the generator; predicting era; replacing Module 3's leak measures; judging overall audio
  quality or lyrics; detecting copying of B (left to Module 3's harmony RRI near 1); using any human answer for design, tuning or
  model selection.
- Constraints: one 16 GB GPU; today 2026-12-12; team code freeze 12/13; Module 1 results by 12/14; listening answers 12/15-12/19;
  report 12/22. Frozen MERT-v1-95M layer-4 frames already cached for all v1 training rows; heads train in under a minute; a new
  MERT build of 8 seams x 1,152 anchors takes about 5 min and 6 GB (47 GB free). Music4All audio local only; English songs only;
  no human labels available for training.
- Success condition: a scorer that, on held-out synthetic data and on the real batch, (1) prefers the musically fitting join when
  both candidates are other recordings, (2) keeps v1's detection of beat, tempo, key, phase, gap, level and fade faults, and (3) no
  longer prefers takes that sound like B; frozen before any formal listening answer, with no human answer used.

(The anchor is copied verbatim from round 0. Two of its phrases are corrected in the proposal below, not here: the pick-level
number "27/32" is replaced by the beat-eligible comparison, and "harmony RRI near 1" is no longer treated as a copy detector.)

## Anchor Check
- Original bottleneck: v1's supervision rewards cues of "same recording"; every project seam joins two recordings; on the real batch
  v1's network ranking is associated with B-like tone balance (rho .221, song-cluster CI [.116, .324]) and it is blind to
  between-recording chroma compatibility (.53).
- Why the revised method still addresses it: it removes the supervision that rewards recording identity, then measures on held-out
  synthetic controls and on the real batch whether the ranking still prefers B-like sound, including a matched-content
  counterfactual that changes only tone balance toward or away from B.
- Reviewer suggestions rejected as drift: none. Option B (making v2 the listening-test primary) is not taken.

## Simplicity Check
- Dominant contribution after revision: a supervision repair. v2 = v1's exact recipe minus the identity contrasts (the b_same_era
  and c_cross_era rows). Between-recording fault contrasts with a pairwise loss are an escalation, used only if a pre-declared
  validation rule fails.
- Components removed or merged: the separate "evaluation protocol" contribution (evaluation now serves the method only); the
  test-time feature-removal fallback; every decision triggered by real-batch results; the pairwise loss as the default.
- Reviewer suggestions rejected as unnecessary complexity: the extra F1+F2-with-BCE control (we make no loss-specific claim).
- Why the remaining mechanism is the smallest adequate route: deletion changes one row filter and nothing else; the new rows are
  evaluation controls built with existing code; escalation reuses the same heads and encoder.

## Changes Made

### 1. Default method is the deletion model; F2 + pairwise only as an escalation
- Reviewer said: try deletion first; keep it if validation shows adequacy; pairwise and F2 are not yet justified; del vs v2 changes data and loss together.
- Action: v2 = v1's recipe byte for byte (BCE, folder balancing, aged views, sigmoid view consistency, epoch selection by v1's
  valid criterion) on v1's rows minus b_same_era and c_cross_era rows in train and valid. A pre-declared validation rule (V1-V3)
  decides whether to escalate. The escalation recipe is fully specified (pairs, macro weights, raw-logit consistency, matched-pair
  selection) but is one bundled recipe; no claim that the loss itself is necessary.
- Reasoning: the smallest change that removes the incentive; nothing else moves, so differences from v1 are attributable to the rows.
- Impact on core method: simpler; the thesis is now "remove the identity reward", tested, not "pairwise is needed".

### 2. Between-recording controls rebuilt with explicit direction, context and gain
- Reviewer said: tempo fallback beyond 6 % and optional genre allow a "fault" to repair a mismatch; use the actual left context;
  one gain and ageing policy; residual-level checks; no phrase claims.
- Action: partner kept only if its tempo gap <= 6 %; the control's partner side is time-stretched to the anchor's beat period
  (explicit tempo match) before the shared move; partner_key rows are rejected when the shifted partner is at least as chroma-
  compatible with the anchor's left 4 s as the control; one gain rule (every right side set to the RMS of the anchor's own natural
  right side over its first 4 s; left side keeps its level); residual level check per kind; only fractional beat phase is shared,
  no bar or phrase alignment is claimed; these are weak labels.
- Impact: the controls now say what they are meant to; they are evaluation rows for the deletion model and training rows only under escalation.

### 3. Matched-content production counterfactual (the reviewer's cleanest check)
- Reviewer said: cross a controlled musical fault with a production change toward/away from B, content and RMS fixed, processing balanced.
- Action: on the real batch, every modern take's new part is EQ'd toward or away from B's third-octave tone balance by half the dB
  difference (mirror-image curves), crossed with a pitch move of 0 or 1 semitone through the same stretcher, then levelled, joined
  and normalised exactly as the batch. The same toward/away contrast on synthetic partner joins (valid, test) feeds validation.
- Impact: separates "rewards B-like production" from "these takes simply join better", for tone balance (not for singer or
  instruments, which this check does not cover; stated as a limit).

### 4. Statistics and gates rewritten
- Reviewer said: paired win rates, not AUC; unrounded per-anchor predictions; paired intervals; per-family noninferiority; raw vs
  beat-gated separate; neutrality needs a bound; beat-eligible baseline for picks; non-collapse; fixture status of the generated set.
- Action: see "Claim-Driven Validation" below. Real-batch numbers are evaluation only, computed once after v2 is frozen.

### 5. Calibration, fallback and wording
- v2 heads are z-scored by their own valid-split logits (fixed reference); v1 stays exactly as frozen. The all-fail fallback is
  explicit (network order over all eight). Wording: known-group separation (not certified artist disjointness); D2 refers to the
  first-run heads; D4 is descriptive; the harmony test is a chroma-compatibility diagnostic; copying is outside both scorers.

### 6. Listening test: Option A
- v1 stays the pre-registered primary and blend-v1 stays frozen. v2 is registered as an exploratory comparator before any formal
  answer, with the disclosure of the seen pick-sheet summary. Adding separately frozen "v2 pick vs random" questions is an owner's
  decision (it lengthens the test); without them no claim is made about the benefit of v2's own picks.

## Revised Proposal

# Research Proposal: Removing the recording-identity reward from a cross-era seam scorer (Module 1, scorer v2)

## Problem Anchor
(verbatim above)

## Technical Gap
v1's b_same_era / c_cross_era negatives are matched on chroma, tempo, level and beat phase, so what separates them from the
natural continuation is mostly identity (timbre, instruments, singer, mix); the head sees [l, r, |l - r|, l*r] and learns that cue
(paired win rates .97-1.00). In the project every candidate is another recording, so this reward can only express how much a
candidate sounds like B. Observed on the real batch: within-seam rho between v1's network score and LTAS RRI = .221 (song-cluster CI
[.116, .324]); v1's picks rank 5.48/8 by LTAS similarity vs 4.91 for a random beat-eligible take (excess .58, CI about
[-.07, 1.17]); between two other recordings v1 does not prefer the chroma-compatible one (.53; chroma .80, MERT cosine .72).
The ageing views fixed one simulated mix chain (first-run heads); they do not cover instruments, singer or groove.

Why naive fixes are not enough: more mix augmentation does not touch instruments or singer; a leak penalty at selection makes
Module 3's metric both selector and judge; test-time EQ removes only tone balance; existing measures trade one blind spot for
another (MusicGen surprise .37 on the harmony test; chroma .46-.68 on beat and phase faults). Pairwise training would not by itself
make rankings identity-invariant (an offset per recording pair cancels inside every pair), so the claim must be tested, not assumed.

## Method Thesis
- One-sentence thesis: deleting the identity contrasts from the seam scorer's supervision removes its reward for "sounds like the
  same recording", which reduces its preference for candidates that sound like the old chorus while keeping musical-fault detection.
- Why smallest adequate: one row filter; same encoder, heads, features, loss, schedule, selection and beat rule.
- Why timely: the frozen music foundation model already encodes harmony and rhythm; the failure is a shortcut in the supervision.

## Contribution Focus
- Dominant contribution: identifying and removing the identity reward in seam-scorer supervision for cross-era joins, with a
  matched-content counterfactual showing whether the production preference goes away.
- Optional supporting contribution: none (between-recording fault contrasts are an escalation path, not a claim).
- Explicit non-contributions: no new architecture or encoder, no era classifier, no generator change, no copy detector, no claim
  that any loss is necessary, no claim of identity invariance for singer or instruments.

## Proposed Method
### Complexity Budget
- Frozen / reused: MERT-v1-95M layer 4 (apart and joint views), the three heads, 15 low features, clean/aged views, v1's loss
  (weighted BCE + sigmoid view consistency), schedule (20 epochs, AdamW 1e-3, weight decay 1e-3, 32 contents per batch), epoch
  selection (v1's valid criterion), seeds 7/17/27, the beat rule, the mean of heads.
- Changed: training/validation rows (identity contrasts removed); per-head calibration by valid-split logits (v1 used its test logits).
- New data: evaluation controls (between-recording faults, production counterfactual), clean view, valid and test anchors only.
- Escalation only: F2 training rows with aged views and the pairwise recipe below.
- Not used: stem or singer swaps, timbre transfer, generator-made positives, era adversary, test-time EQ or feature masking, leak or
  copy terms, MusicGen fusion.

### System Overview
```
v2 training rows   cross_era_full: natural, a_beats, a_half, d_loud, d_skip, d_fade        (b_same_era, c_cross_era removed)
                   key_tempo:      natural_moved, f_key, f_tempo, f_off                     (b_clash is test only, as before)
                   x clean / aged views; v1's loss and schedule; 3 heads x 3 seeds
calibration        each head-seed: z = (logit - mean_valid) / sd_valid
inference          mean over seeds and heads; minus 100 if no one beat grid at one tempo fits 8 s each side (same_tempo < -2)
                   all takes fail -> the network order over all of them; one passes -> that one
```

### Evaluation controls (new rows; valid and test anchors; clean view)
- Partner = the anchor's existing c_cross_era partner (other era, same split, other group), kept only if its tempo gap <= 6 %.
- partner_moved (control): left = the anchor's 8 s before the seam; right = the partner from its own point of the same kind and the
  same fractional beat phase, time-stretched to the anchor's beat period; then both sides moved alike by half of the anchor's draw
  (pitch +-semitones/2, tempo +-jump/2, key_tempo_seams.py's draws and stretcher).
- partner_key / partner_tempo / partner_off: the partner side moved the other way in pitch (a key jump of 1-6 semitones) or tempo
  (a jump of 5-12 %), or started 1/4-3/4 beat late. A partner_key row is dropped when the shifted partner's first 4 s are at least
  as chroma-similar to the anchor's last 4 s as the control's.
- partner_toward / partner_away: the control with the anchor's side EQ'd toward or away from the partner's third-octave tone balance
  by half the dB difference (clipped to +-6 dB, zero-phase, mirror-image curves), RMS restored.
- Gain: the left side keeps its level; every right side is set to the RMS of the anchor's own natural right side over 4 s.
  Check: the mean level-jump features must agree within 0.5 dB between the control and each other kind.
- No bar or phrase alignment is claimed; labels are weak (a fault should make the same material worse).

### Escalation recipe (only if V1-V3 fail for the deletion model)
- Add partner_moved / partner_key / partner_tempo / partner_off rows for train, valid and test with clean and aged views (one ageing
  parameter set per anchor, same side for every kind).
- Loss per anchor and view: pairs natural -> {a_beats, a_half, d_*}, natural_moved -> {f_key, f_tempo, f_off}, partner_moved ->
  {partner_key, partner_tempo, partner_off}; softplus(z_bad - z_good), each fault kind weighted equally (1 / its pair count);
  plus 0.1 x mean (z_clean - z_aged)^2 over contents and 1e-3 x mean z^2. Batches of 8 whole anchors. Epoch chosen by the valid
  macro matched-pair win rate. One bundled recipe; no claim about the loss alone.

### Validation decision rule (valid split only, synthetic, decided before any test or real-batch number is computed)
Matched-pair win rate = mean over pairs of one anchor of 1[z_good > z_bad] + .5 x 1[tie], network score without the beat rule.
- V1 between recordings: partner_key, partner_tempo, partner_off vs partner_moved each >= .70, macro mean >= .80.
- V2 fault retention: macro mean over the 8 within-recording kinds >= v1's - .03, and no kind more than .05 below v1.
- V3 production: |win(toward over away) - .5| <= .10, or at least .10 closer to .5 than v1's.
Deletion passes all three -> v2 = deletion. Otherwise build the escalation and adopt it if it passes all three; if neither does,
adopt the one passing more (tie: deletion) and report the failures. Then freeze v2 (SHA-256 of model files and code) before
running any test-split or real-batch evaluation and before any formal listening answer.

### Integration into the team pipeline
- Per seam: candidates -> beat rule -> v2 order. v2 is a seam-only score; it never reads Module 3's measures in development,
  selection or inference, so those measures remain separate outcomes for the chosen takes. A combined team rule (e.g. v2 top 3,
  then Module 3's reranker) must report its selected-on measures as such and be validated with measures it did not select on.
- Copying: neither v1 nor v2 protects against it, and harmony RRI near 1 is not a copy detector; flagged to the team as out of scope.

### Failure Modes and Diagnostics
- Flat or arbitrary real-take order: inter-seed agreement and within-seam spread (below); constant scores count as failures.
- Identity still detectable: natural vs b_same_era / c_cross_era win rates on test (descriptive); the real-batch counterfactual.
- Lost continuity cues that coincide with identity changes: per-family results; v1 remains available.
- Beat rule dominance: 2 seams with no passing modern take and 4 with one are reported separately; v2 can change only the other 26.
- Calibration: valid-logit z-scores; the 4 s synthetic beat clips vs 8 s per side in deployment are reported, not mixed.

## Claim-Driven Validation
### Claim 1: on held-out synthetic data v2 keeps fault detection and is better between recordings
- Test split (256 anchors; 85-86 for each d_* kind; 241 harmony pairs; partner rows after checks), v1 vs v2, network without the
  beat rule and with it reported separately; matched-pair win rates from unrounded per-anchor scores; paired bootstrap over anchors
  (10,000), with a sensitivity resampling connected anchor-partner components (partners are reused up to 3 times).
- C1a harmony (b_same_era vs b_clash) and partner_key / tempo / off: v2 - v1 with paired 95% CI; the claim "better between
  recordings" needs the harmony CI lower bound > 0. Targets .65 and .80 are advancement targets, not claims.
- C1b retention: for each within-recording kind, one-sided 95% lower bound of v2 - v1 > -.05 (noninferiority); kinds with about
  85 pairs may be inconclusive and are reported so.
- C1c production (synthetic): v2's |win(toward) - .5| smaller than v1's, paired CI.
- Descriptive: natural vs b_same_era / c_cross_era (how detectable another recording still is).

### Claim 2: on the real batch v2 no longer prefers B-like takes (evaluation only, computed once after the freeze)
- C2a (primary): within-seam Spearman between the network score and LTAS RRI over the 8 modern takes, averaged over 32 seams;
  claim "reduced association" if the paired song-cluster (16 songs, both seams together, 20,000 resamples) 95% CI of
  rho_v2 - rho_v1 lies below 0. "No meaningful preference" only if the upper 95% bound of rho_v2 is below .10; otherwise
  "reduced, not shown neutral".
- C2b (matched content): on the 1,024 counterfactual seams, production effect = score(toward) - score(away) at the same pitch
  condition, fault effect = score(in key) - score(1 semitone off) at the same EQ, both in v1's and v2's own valid-SD units and as
  win rates; claim if v1's production effect > 0 (one-sided CI) and v2 - v1 < 0 (CI), with v2's fault effect > 0 (CI).
  Manipulation check: LTAS RRI(toward) > LTAS RRI(away) for every take.
- Descriptive: picks' LTAS rank vs the beat-eligible random baseline (v1 5.48 vs 4.91) on the 26 seams v2 can change; number of
  changed picks; inter-seed agreement (within-seam Spearman between seeds, per head) and within-seam spread vs v1 (flag collapse
  if below half of v1's); own vs modern among beat-passing takes; mean of ltas/bright/width RRI; the generated fixture (3 songs).

## Listening test (Option A; owner decides A2)
- Unchanged: v1 primary, blend-v1, all frozen picks, pages and the 12/11 analysis.
- Exploratory E-v2, registered before any formal answer: on every presented pair of two modern takes (v1 vs random, blend vs random,
  human vs random; 96 questions), the share of votes for the take v2 ranks higher, compared with the same share for v1, paired by
  question with song-cluster intervals, no multiplicity correction, labelled exploratory. It does not estimate the benefit of v2's
  own picks.
- A2 (owner's choice): add separately frozen "v2 pick vs random" questions for the seams where v2's pick differs from v1's.

## Experiment Handoff Inputs
- Must-prove claims: C1a-c, C2a-b.
- Must-run: deletion model; v1 on the same rows; evaluation controls; real-batch counterfactual. Escalation only by rule.
- Critical data: Music4All synthetic valid/test; real batch (32 seams); Module 3's LTAS RRI (evaluation only).
- Highest-risk assumptions: same-recording fault learning transfers to joins between recordings (tested by V1 and C1a); the
  remaining association is mostly tone balance (C2b covers only that).

## Compute & Timeline Estimate
- GPU: deletion training about 5 min; control and counterfactual rows about 3 min; real batch 1,408 seams about 10 min;
  escalation (if needed) about 5 min build and 15 min training. Under 1 GPU-hour.
- No annotation. Implement and decide 12/12; freeze and evaluate by 12/13; all before 12/14 and before any formal answer.
