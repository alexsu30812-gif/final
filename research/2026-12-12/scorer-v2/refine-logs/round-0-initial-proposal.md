# Research Proposal: Identity-controlled seam scoring for cross-era joins (Module 1, scorer v2)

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

## Technical Gap
v1's negatives b_same_era and c_cross_era (another recording, matched for chroma, tempo, level and beat) leave only identity cues
(timbre, instruments, singer, mix) to separate them from the natural continuation, and the head can compare the two sides directly
([l, r, |l - r|, l*r]). v1 learned that cue (AUC .97-1.00). The ageing views plus the consistency term removed the simulated mix
ageing (both_aged_minus_one_side +.08-.12 SD vs +1.05 without), but real era differences are arrangement, instruments, singer and
groove, which a mix chain does not simulate (Module 3 found the same: modernising B's mix did not stop the leak). In deployment
every candidate is "another recording", so the identity cue is useless for ranking candidates and harmful where candidates differ
in how much they sound like B.

Why naive fixes are not enough:
- More ageing augmentation: covers the mix only, not instruments or singer (D2, Module 3's small experiment).
- Subtract a leak term (e.g. production RRI) at selection: uses Module 3's metric as both selector and judge, and leaves v1 blind to
  harmony between recordings.
- Test-time EQ / level matching of the two sides: removes tone balance only.
- Drop the identity negatives: removes the shortcut, but the model then never trains on a join between two recordings, the only
  kind it will score, so harmony between recordings stays untrained (kept as the deletion check below).
- Switch to an existing measure: MusicGen surprise is closer to neutral on production (rho +.06) but scores the harmony test at .37;
  chroma is harmony-aware but weak on beat/phase faults (.46-.68). Choosing among them by their agreement with past ratings is not
  allowed here.

Smallest adequate intervention: change only the training signal. Every supervised comparison holds both recordings fixed, so the
only thing that can differ between the better and the worse seam is a controlled musical fault; and add the deployment regime,
joins between two different recordings, to those comparisons.

## Method Thesis
- One-sentence thesis: a seam scorer trained only on identity-controlled fault contrasts (same two recordings, with vs without a
  musical fault), including contrasts between two different recordings, ranks cross-era joins by musical fit instead of by how much
  the new part sounds like the old recording.
- Why this is the smallest adequate intervention: same frozen encoder, same heads, same features, same beat rule; one loss change
  (pairwise within contrast groups instead of BCE on absolute labels), one row filter (no identity contrasts), and one batch of new
  rows built with the existing stretcher code.
- Why timely: the frozen music foundation model (MERT) already encodes harmony and rhythm; the failure is a shortcut in the
  supervision, so the fix belongs in the supervision rather than in a bigger model.

## Contribution Focus
- Dominant contribution: identity-controlled contrastive supervision for seam scoring between recordings of different eras, with
  evidence that it removes v1's preference for B-like takes while keeping fault detection.
- Optional supporting contribution: an evaluation protocol that separates "musical fit" from "sounds like B" without human labels:
  the between-recording harmony test, between-recording fault tests, and within-seam correlation with Module 3's production RRI on
  real generated takes.
- Explicit non-contributions: no new architecture, no new encoder, no era classifier, no generator change, no copy detector.

## Proposed Method
### Complexity Budget
- Frozen / reused: MERT-v1-95M layer 4 (both input views: sides apart, and both sides in one 8 s pass), the three heads
  (joint_attention, joint_mlp, apart_attention) and their training loop, 15 low features, clean/aged views and the view-consistency
  term, valid-set model selection, 3 seeds, the beat rule (same_tempo > -2), z-scoring by synthetic-test logits, mean of heads.
- New trainable components: none (the same heads retrained).
- New data: one contrast family between two recordings (below), built with key_tempo_seams.py's stretcher and ageing code.
- Tempting additions intentionally not used: stem-swapped singers or instruments as positives (Demucs), timbre transfer, generator-
  made cross-era positives (no labels), gradient-reversal era adversary, test-time EQ matching, a leak penalty term, MusicGen fusion.

### System Overview
```
training rows (Music4All, artist-disjoint)                 per anchor, per view (clean / aged)
  F1 within one recording   natural        vs a_beats, a_half, d_loud, d_skip, d_fade        (existing rows)
                            natural_moved  vs f_key, f_tempo, f_off                          (existing rows)
  F2 between recordings     partner_moved  vs partner_key, partner_tempo, partner_off        (new rows)
  removed                   natural vs b_same_era / c_cross_era                              (identity contrasts)
loss = mean over pairs (pos, neg) of the same anchor, family and view of softplus(z_neg - z_pos)  +  view-consistency term
inference (unchanged): z-scored mean of the 3 heads (3 seeds each), minus 100 when no one beat grid at one tempo fits both sides
```

### Core Mechanism
- Input / output: unchanged; one score per seam; only order within a seam's candidates is used.
- F2 rows: for each anchor, its existing c_cross_era partner (other era; tempo within 6 %; same genre family where possible; most-like
  chroma; starts at the same place in the beat; level set to the natural right side's). As in key_tempo_seams.py, draw a pitch shift
  of 1-6 semitones and a tempo jump of 5-12 %, move both sides alike by half of each (partner_moved), then move the partner side the
  other way in pitch (partner_key) or tempo (partner_tempo), or start it 1/4-3/4 beat late (partner_off). Every side goes through the
  same stretcher, so processing traces are no cue. Clean and aged views as in v1. Same splits as the anchor.
- Training signal: pairwise logistic loss within (anchor, family, view); no absolute labels, so the model is never told that a
  join between recordings is better or worse than a recording's own continuation; it only learns what a fault does to the same
  material. Positive/negative balance per family as in v1 (each fault kind contributes equally).
- Why this is the main novelty: it removes the identity shortcut at its source and trains in the deployment regime (two recordings,
  often two eras), which neither deleting the negatives nor augmenting the mix does.

### Modern Primitive Usage
- MERT-v1-95M (frozen, self-supervised music foundation model) is the representation; no LLM, diffusion or RL component is needed,
  because the bottleneck is the supervision, not representation capacity or search. Intentionally conservative.

### Integration into the team pipeline
- Best-of-N per seam: candidates -> beat rule -> v2 rank. Module 3's harmony RRI, production RRI and era shift stay independent
  judges of the chosen takes (v2 never reads them). If the team wants one combined rule (e.g. v2 top 3, then Module 3's reranker),
  the evaluation of that rule must use measures neither stage selected on (listening, or held-out metrics).

### Training Plan
1. Build F2 rows (new script `tools/identity_blind.py build`, reusing key_tempo_seams.moved and cross_era_training.age): 1,152
   anchors x 4 kinds x 2 views; MERT frames apart and joint, as v1.
2. Train v2: F1 + F2 rows, identity contrasts removed, pairwise loss, 3 heads x 3 seeds (seeds 7, 17, 27), 20 epochs, select the epoch
   by valid mean pairwise AUC over all fault kinds of F1 and F2.
3. Deletion check v2-del: v1's exact recipe (BCE, same rows) minus the b_same_era / c_cross_era rows.
4. Score the synthetic test sets and the 384 real takes with v1, v2-del, v2; freeze v2 (file hashes) before 12/14 and before any
   formal listening answer.

### Failure Modes and Diagnostics
- v2 becomes flat on real takes (no discrimination among modern takes): check the within-seam spread and the seed agreement of picks.
- Identity still leaks through low features or the |l - r| term: check the within-seam rho with production RRI and the c_minus_b
  bias; fallback (pre-specified): test-time removal of the level/centroid low features.
- F2 partner joins are themselves poor (weak labels): the pairwise loss only asks that adding a fault makes them worse.
- Pairwise training loses the within-recording faults: compare F1 AUCs with v1; v2-del isolates the cost of removing identity rows.

### Novelty and Elegance Argument
Seam/transition scorers in music generation and DJ work are trained on "true continuation vs another excerpt" (e.g. contrastive
next-segment or splice detection). When the deployment joins different recordings across eras, that objective rewards timbre
identity. Holding identity fixed inside every contrast is the minimal change that removes the shortcut while keeping the scorer
learned (not a hand-made checklist). The claim is mechanism-level and testable without human labels.

## Claim-Driven Validation Sketch
### Claim 1 (main): v2 ranks joins between recordings by musical fit, without losing fault detection
- Minimal experiment: synthetic test split (241-256 anchors): harmony test (most-like vs least-like chroma partner, unprocessed),
  F2 fault AUCs on held-out partners, F1 fault AUCs, era-bias checks; v1 vs v2-del vs v2, paired by anchor, bootstrap over anchors.
- Baselines / ablations: v1; v2-del (identity rows removed, BCE); chroma and MERT cosine as reference measures.
- Metric: AUC per kind; harmony test win rate.
- Expected evidence (pre-specified gates): harmony test >= .65 and at least .10 above v1 (CI excludes 0); F2 fault AUCs >= .80;
  mean of F1 fault AUCs within .03 of v1.

### Claim 2 (topic): v2 no longer prefers B-like takes on the real batch
- Minimal experiment: 32 seams x 8 modern takes; within-seam Spearman of the v2 score (heads, no beat rule) with LTAS RRI and with
  the mean of ltas/bright/width RRI; song-cluster bootstrap (16 songs); paired v2 - v1 difference; LTAS rank of v2's picks;
  own-minus-modern gap among beat-passing takes (descriptive only); number of picks that change; ACE-Step known-fault set
  ("generated": other song, half beat, semitone) within .03 of v1.
- Expected evidence (pre-specified gates): mean within-seam rho with LTAS RRI <= .05 with a song-cluster CI including 0, and lower
  than v1's +.22 with a paired CI excluding 0; known-fault results within .03.

## Experiment Handoff Inputs
- Must-prove claims: C1, C2.
- Must-run ablations: v2-del (deletion check); F2 without F1's identity removal is not run (it would keep the shortcut).
- Critical datasets / metrics: Music4All synthetic test split; real batch (32 seams); Module 3 production RRI; harmony test.
- Highest-risk assumptions: that identity cues are what drive D3-D4 (not musical style); that MERT layer-4 frames carry enough
  harmony for a between-recording harmony judgment (MERT cosine alone gets .72 on the harmony test, so it is plausible).
- Open decision for the owner (validation, not method): the listening test is frozen on v1's picks. Option A: keep it; register v2
  as an exploratory comparator before any answer. Option B: replace v1's picks by v2's before the pages are built (new freeze, a
  change to the pre-registered primary). The reviewer is asked which is sounder.

## Compute & Timeline Estimate
- GPU: F2 build ~10 min; 18 heads x ~40 s; scoring 384 takes ~5 min; synthetic tests from cached frames. Under 1 GPU-hour.
- Data / annotation cost: none (no human labels).
- Timeline: implement and run 12/12-12/13; freeze v2 by 12/14 before any formal answer.
