# Round 2 Refinement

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

(Verbatim from round 0. As before, two phrases are superseded in the proposal: the pick comparison now uses the beat-eligible
baseline, and "harmony RRI near 1" is not treated as a copy detector.)

## Anchor Check
- Original bottleneck: v1's supervision rewards cues of "same recording"; every project seam joins two recordings; v1's network
  ranking of real takes is associated with B-like tone balance (rho .221, song-cluster CI [.116, .324]) and v1 does not prefer the
  chroma-compatible partner between two other recordings (.53).
- Why the revised method still addresses it: the method is unchanged (remove the identity contrasts); this round makes the decision
  rule safe (a model that loses fault detection cannot be adopted), makes the v1/v2 comparison fair (common calibration rows), and
  pins down the matched-content EQ counterfactual so its result can only mean "sensitivity to this tone-balance change".
- Reviewer suggestions rejected as drift: none.

## Simplicity Check
- Dominant contribution: removing the identity reward from the seam scorer's supervision (deletion model), tested for what it
  changes in ranking between recordings.
- Removed this round: the pitch factor of the real-batch counterfactual (fault sensitivity is tested by the between-recording
  controls); the "adopt the one passing more" fallback; the descriptive mean of ltas/bright/width RRI (LTAS only; single features
  in an appendix).
- Rejected as unnecessary: none of the reviewer's round-2 requests; all are specifications, not new components.
- Why still the smallest route: one row filter; everything added this round is a rule or a check.

## Changes Made

### 1. Decision rule repaired (reviewer action 1)
- Reviewer said: retention must be mandatory; define low support; escalate only for the failure F2 addresses; if nothing passes,
  keep v1 operational; use the absolute V3 band.
- Action: V1, V2, V3 are all mandatory; per-kind floors depend on support; escalation only when the deletion model passes V2 and V3
  and fails V1; otherwise no escalation; if no candidate passes, v1 stays the operational scorer and v2 is reported as an
  exploratory result. V3 uses only the absolute band [.40, .60].
- Impact: a model with a serious loss on gaps or level jumps can no longer be adopted.

### 2. Common calibration and a validation-only training path (action 2)
- Reviewer said: test-SD vs valid-SD calibration changes ensemble weights; score v1's checkpoints on the same validation rows for the
  mechanism comparison; do not compute test outputs before the freeze.
- Action: one calibration reference (the valid rows of the retained kinds, both views); v2 and "v1-recal" (v1's checkpoints) are
  both z-scored on it. Frozen v1 stays as is for operational comparisons. Training writes valid outputs only; test-split and
  real-batch outputs are computed once, by a separate step, after the freeze.

### 3. EQ counterfactual fully specified (action 3)
- Action: one level-independent curve per take and its exact signed mirror; zero-phase, padded and trimmed; levelled, joined and
  given one common output gain per take, no limiter; per-pair local level, crest and achieved-LTAS checks; ungated network score
  as the primary outcome; paired, song-cluster resampling; effect size relative to within-seam spread. Same render rule for the
  synthetic EQ rows used by V3.

### 4. Denominators and wording (action 4)
- Pick LTAS rank vs beat-eligible random: all 32 seams 5.48 vs 4.91 (deployed policy); 28 changeable seams 5.64 vs 4.98;
  26 seams with at least two passers 5.58 vs 5.02 (verified).
- "No meaningful positive LTAS association" needs the upper 95% bound below .10; "neutral" needs the 90% CI inside [-.10, .10].
- Constant-score seams: counted as collapse; in the reduction test such a seam gets v2's rho = v1's rho (no credit).
- Each claim is tied to its own comparison (below). The freeze is prospective for v2 outputs; v1's real-batch results motivated
  the revision and are not a held-out test of it.

## Revised Proposal

# Research Proposal: Removing the recording-identity reward from a cross-era seam scorer (Module 1, scorer v2)

## Problem Anchor
(verbatim above)

## Technical Gap
v1's b_same_era / c_cross_era negatives are matched on chroma, tempo, level and beat phase, so what separates them from the natural
continuation is mostly identity (timbre, instruments, singer, mix); the head sees [l, r, |l - r|, l*r] and learns that cue (paired
win rates .97-1.00). In the project every candidate is another recording, so this reward can only express how much a candidate
sounds like B. On the real batch: within-seam rho between v1's network score and LTAS RRI .221 (CI [.116, .324]); v1's picks rank
5.48/8 by LTAS similarity vs 4.91 for a random beat-eligible take (all 32 seams); between two other recordings v1 does not prefer
the chroma-compatible one (.53; chroma .80, MERT cosine .72). The ageing views fixed one simulated mix chain in the first-run
heads; they do not cover instruments, singer or groove. Pairwise training would not make rankings identity-invariant by itself
(a recording-pair offset cancels inside every pair), so every claim below is measured, not assumed.

## Method Thesis
- One-sentence thesis: deleting the identity contrasts from the seam scorer's supervision removes its reward for "sounds like the
  same recording"; we test whether that reduces its preference for candidates that sound like the old chorus while keeping
  musical-fault detection.
- Smallest adequate: one row filter; same encoder, heads, features, loss, schedule, epoch selection and beat rule.
- Timely: the frozen music foundation model already encodes harmony and rhythm; the failure is in the supervision.

## Contribution Focus
- Dominant contribution: identifying and removing the identity reward in seam-scorer supervision for cross-era joins, and measuring
  what that changes: LTAS association on real takes, sensitivity to a controlled EQ change toward B, ranking on between-recording
  controls, and fault retention.
- Supporting contribution: none. The F2 recipe is an escalation path.
- Non-contributions: no new architecture or encoder, no era classifier, no generator change, no copy detector, no loss-specific
  claim, no invariance claim for singer or instruments.

## Proposed Method
### v2 (deletion model)
- Rows: v1's rows (cross_era_full + key_tempo) in v1's order; b_same_era and c_cross_era removed from the train and valid index
  lists only (rows stay in place, so cached joint frames keep their row mapping); they remain in test as a diagnostic.
- Recipe: v1's exactly (weighted BCE balanced within each folder, sigmoid view consistency, 20 epochs, AdamW 1e-3, weight decay
  1e-3, 32 contents per batch, epoch chosen by v1's valid criterion (mean pooled AUC over the kinds present), heads joint_attention,
  joint_mlp, apart_attention, seeds 7/17/27).
- Validation-only path: training writes valid logits only.
- Calibration reference R_cal: the valid rows of the retained kinds, clean and aged. Each head-seed of v2, and of v1's existing
  checkpoints ("v1-recal"), is z-scored by its mean and SD on R_cal. Frozen v1 keeps its own calibration for operational comparisons.
- Inference: mean over seeds and heads; the beat rule (minus 100 when same_tempo < -2 over 8 s each side); all takes fail -> the
  network order over all of them; exactly one passes -> that one.

### Between-recording controls (new rows, valid and test anchors, clean view)
- Partner: the anchor's c_cross_era partner, kept only with a tempo gap <= 6 %. Counts attempted and retained are reported per kind.
- partner_moved (control): left = the anchor's 8 s before its seam; right = the partner from its own point of the same kind and the
  same fractional beat phase, time-stretched to the anchor's beat period; both sides then moved alike by half of the anchor's draw
  (key_tempo_seams.py: pitch +-semitones/2, tempo +-jump/2, the same stretcher for every side).
- partner_key / partner_tempo / partner_off: the partner side moved the other way in pitch (key jump of 1-6 semitones) or tempo
  (jump of 5-12 %), or started 1/4-3/4 beat late. A partner_key row is dropped when the shifted partner's first 4 s are at least as
  chroma-similar to the anchor's last 4 s as the control's.
- partner_toward / partner_away: the control with the anchor's (left) side EQ'd by the render rule below, toward or away from the
  partner's tone balance.
- Gain: the left side keeps its level; every right side is set to the RMS of the anchor's own natural right side over 4 s; the
  scorer's level features must agree within 0.5 dB between each kind and its control (reported per kind).
- Weak labels; only fractional beat phase is shared; no bar or phrase alignment is claimed.

### EQ render rule (synthetic EQ rows and the real-batch counterfactual)
- Curve: third-octave spectra (26 bands, 50 Hz-16 kHz) of the mono mix of each side over the time next to the seam (real batch:
  7.7 s as Module 3's production RRI; synthetic: the 8 s contexts), each normalised to 0 dB total power;
  D = clip(t_other - t_side, -12, 12) dB; toward = +D/2, away = -D/2 (exact signed mirror), interpolated linearly in log
  frequency, constant beyond the edge bands.
- Apply: zero-phase gain in the FFT domain over the whole side (both channels alike), with 1 s reflect padding, trimmed after.
- Level: synthetic: RMS of the EQ'd side restored to the original over the 4 s next to the seam. Real batch: the batch's own
  `level()` per condition (LUFS of the 8 s next to the seam set 1.5 dB below B, clipped to +-8 dB), the batch's 250 ms
  equal-power crossfade, the 16 s cut, then one common linear output gain per take (the gain the unprocessed take received in the
  batch), no limiter; if a sample would exceed full scale, both conditions of that take get the same extra reduction. Saved as
  48 kHz PCM16 like the batch and scored the same way (24 kHz mono, `score_seams.rendered`).
- Checks per pair, on the rendered new-part side next to the seam: absolute level differences over the scorer's 0.4 / 1.5 / 3.9 s
  windows (pass <= 0.5 dB), crest-factor difference (reported), achieved LTAS distance to B (toward < away for every take),
  reported by entry/exit. Primary analysis uses all pairs; a sensitivity analysis drops pairs failing the level check.

### Escalation recipe (only if the deletion model passes V2 and V3 and fails V1)
- Add partner_moved / partner_key / partner_tempo / partner_off rows for train, valid and test with clean and aged views (one
  ageing parameter set per anchor, same side for every kind).
- Loss per anchor and view: pairs natural -> {a_beats, a_half, d_*}, natural_moved -> {f_key, f_tempo, f_off}, partner_moved ->
  {partner_key, partner_tempo, partner_off}; softplus(z_bad - z_good), each fault kind weighted equally (1 / its pair count);
  plus 0.1 x mean (z_clean - z_aged)^2 over contents and 1e-3 x mean z^2; batches of 8 whole anchors; epoch chosen by the valid
  macro matched-pair win rate; validation-only path; same calibration rule. One bundled recipe; no loss-specific claim; the deletion
  model's results are kept and reported alongside.

### Validation decision rule (valid split only; decided before any test-split or real-batch output exists)
Matched-pair win rate = mean over pairs of one anchor and view of 1[z_good > z_bad] + .5 x 1[tie], ungated network score, R_cal
calibration; v1 means v1-recal on the same rows. Paired gains and losses per kind are published with the decision.
- V1 between recordings: macro mean of partner_key / partner_tempo / partner_off >= .80, and each kind with >= 60 retained pairs
  >= .70 (kinds below 60 pairs: reported, not floored).
- V2 retention: macro mean over the 8 within-recording kinds (a_beats, a_half, d_loud, d_skip, d_fade, f_key, f_tempo, f_off)
  >= v1's - .03; each kind >= v1's - .05 when it has >= 100 valid pairs, >= v1's - .12 when fewer (the d_* kinds have about 42-43).
- V3 production: win(partner_toward over partner_away) within [.40, .60]; the mean displacement relative to the within-anchor
  spread is reported.
- Adopt the deletion model if V1, V2 and V3 all hold. If it holds V2 and V3 but fails V1, build the escalation and adopt it if it
  holds all three. In every other case adopt nothing: v1 stays the operational scorer (pipeline and listening test unchanged) and
  the deletion model is reported as an exploratory result.
- Then freeze (SHA-256 of model files, code and decision.json) and compute test-split and real-batch outputs once.

### Integration into the team pipeline
- Per seam: candidates -> beat rule -> v2 order. v2 never reads Module 3's measures in development, selection or inference, so they
  remain separate outcomes for the chosen takes. A combined team rule (e.g. v2 top 3, then Module 3's reranker) must report its
  selected-on measures as such and be validated with measures it did not select on.
- Copying: neither v1 nor v2 protects against it; harmony RRI near 1 is not a copy detector; flagged to the team as out of scope.

## Claim-Driven Validation (computed once after the freeze; every claim limited to its own comparison)
Statistics: matched-pair win rates from unrounded per-anchor scores; synthetic: paired bootstrap over anchors (10,000) with a
sensitivity that resamples connected anchor-partner components; real batch: paired song-cluster bootstrap (16 songs with all their
seams, takes and conditions, 20,000). Ungated network and beat-gated results are reported separately. Mechanism comparisons use
v1-recal; operational comparisons use frozen v1; both are reported.

### C1 synthetic test split (256 anchors; d_* about 85 each; 241 harmony pairs; partner rows as retained)
- C1a "better chroma-compatibility ranking between recordings": harmony test (b_same_era most-like vs b_clash least-like, both
  unprocessed, different partners): v2 - v1 paired 95% CI lower bound > 0.
- C1b "detects musical faults between recordings": partner_key / tempo / off on test: macro >= .80, each >= .70, and v2 - v1 not
  below -.05 (one-sided 95%).
- C1c "keeps within-recording fault detection": each of the 8 kinds, one-sided 95% lower bound of v2 - v1 > -.05; kinds with about
  85 pairs may be inconclusive and are reported as such.
- C1d "less sensitive to a controlled EQ change toward the other recording": partner_toward vs partner_away on test, |win - .5| and
  mean displacement, v2 vs v1 paired.
- Descriptive: natural vs b_same_era / c_cross_era (how well another recording can still be told apart).

### C2 real batch (32 seams x 8 modern takes; 16 songs)
- C2a primary, "reduced LTAS association": within-seam Spearman between the ungated network score and LTAS RRI over the 8 unprocessed
  modern takes, mean over 32 seams; paired 95% CI of mean(rho_v2 - rho_v1) below 0. "No meaningful positive association" if the
  upper 95% bound of mean rho_v2 < .10; "neutral" only if its 90% CI lies inside [-.10, .10]. Constant-score seams count as
  collapse and get rho_v2 = rho_v1 in the reduction test.
- C2b "less sensitive to an EQ change toward B": the 512 counterfactual renders (256 takes x toward/away). Per take
  delta = z(toward) - z(away), ungated network score; claim v1's sensitivity if its mean delta has a one-sided 95% lower bound > 0,
  and v2's reduction if mean(delta_v2 - delta_v1) has a 95% upper bound < 0; also paired win rates and delta relative to the
  within-seam SD of the unprocessed takes. Interpreted as sensitivity to this EQ change only (residual level or crest differences
  are reported and limit the attribution).
- Descriptive (deployed policy): picks' LTAS rank vs the beat-eligible random baseline on all 32 seams (subsets labelled: 28
  changeable, 26 with at least two passers); changed picks among the 28; non-collapse (mean within-seam inter-seed Spearman per head
  and within-seam spread; collapse if below half of v1's or any constant-score seam); own vs modern among beat-passing takes;
  single production features; the generated fixture (3 songs).

## Listening test (Option A; owner decides A2)
- Unchanged: v1 primary, blend-v1, all frozen picks, pages and the 12/11 analysis.
- Exploratory E-v2, registered before any formal answer: on every presented pair of two modern takes (v1 vs random, blend vs random,
  human vs random; 96 questions), the share of votes for the take v2 ranks higher, compared with the same share for v1, paired by
  question with song-cluster intervals, no multiplicity correction, labelled exploratory; it does not estimate the benefit of v2's
  own picks. The registration discloses that the executor saw one pick sheet's summary against v1.
- A2 (owner's choice): separately frozen "v2 pick vs random" questions for the seams where v2's pick differs from v1's; their
  estimate applies to those seams only.

## Experiment Handoff Inputs
- Must-prove claims: C1a-d, C2a-b (each worded only as far as its comparison supports).
- Must-run: deletion model; v1-recal; controls and EQ rows; real-batch EQ renders; the decision; the freeze; one evaluation run.
- Highest-risk assumptions: same-recording fault learning transfers to joins between recordings (V1, C1a-b); the remaining
  association is mostly tone balance (C2b covers only that).

## Compute & Timeline Estimate
- GPU: deletion training about 5 min; controls and EQ rows about 3 min; 512 renders plus 384 takes scored about 6 min; escalation
  (if triggered) about 5 min build and 15 min training. Under 1 GPU-hour.
- No annotation. Implement, decide and freeze 12/12; evaluate 12/12-12/13; all before 12/14 and before any formal answer.
