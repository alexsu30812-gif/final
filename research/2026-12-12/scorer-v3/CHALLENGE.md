# Paired partner challenge (plan, written before the run)

2026-12-12 23:46. The frozen-head, validation-only check that Codex suggested in round 1 (Part D), run with the owner's go-ahead.
Code: `tools/paired_challenge.py`. Nothing is trained, tuned or thresholded; no test rows and no one's answers are read.

## Question

v3's training puts every between-recording fault on the right side (the partner), and the right side is the side that is processed
differently between good and bad seams. Does v3's advantage on faults between two recordings come from the music at the join, or from
a cue tied to the right side and its processing?

## Construction

Valid split, clean view. Each valid anchor with each of its two partners (same era and other era, tempo gap at most 6 %), drawn
exactly as `scorer_v3.partner_job`: the same key, tempo and offset draws per anchor.

- **G (good):** the anchor moved by the key and tempo draw, the partner moved alike and stretched to the anchor's beat
  (v3's `partner_moved`).
- **Right-side faults (as v3's training rows):** the partner moved the other way in key (`key`) or in tempo (`tempo`), or started 1/4 to 3/4 of
  a beat late (`off`). The left side is G's.
- **Left-side faults (new):** the anchor moved the other way in key or in tempo, or ending 1/4 to 3/4 of a beat late. The right side is G's.
- **Processing exposure:** every side of every version goes through the same stretcher with a move of the same size. A fault is a change
  of direction or of start point, never extra processing.
- **Levels:** every right side is set to the anchor's own continuation level over 4 s, as in v3. Every left side is set to G's left level over 4 s.
- **Key filter:** a key fault counts only if it lowers the chroma match, as in v3, judged on each side separately. The primary key comparison
  uses pairs where both sides' key faults pass the filter, so the two sides compare the same pairs.

## Measures

- **Matched-pair win:** score(G) > score(fault) for the same anchor, partner and draw; ties count 1/2. Reported for v1, v2, n4 and v3, by
  fault (`key`, `tempo`, `off`), by side and as the macro mean of the three faults.
- **Intervals:** 95 % intervals resampling anchors (10,000 draws).
- **Three inputs to the same frozen heads:**
  1. **Full:** the scorer's normal input.
  2. **Clamped:** the eight level features of every fault version replaced by G's, as in the EQ check.
  3. **4 s a side:** the low features of `score_cuts.py --sides-only`, the format of the teammates' 12 s m2a clips. MERT frames are the same.

## Reading, fixed now

- **Primary:** the paired difference v3 − v1 in macro win rate on the **left** side with full input.
  - **Survives:** its 95 % interval lies above 0. The advantage is not only a right-side cue.
  - **Collapses:** otherwise. Report it as sensitivity to the construction or to processing cues.
- **Also reported:** the same difference on the right side, the side gap for each scorer (right − left), the per-fault and per-partner-era
  numbers, the clamped and 4 s inputs.
- **Caveat:** the right-side valid rows are v3's own valid rows, which chose its epoch. Its right-side numbers are therefore optimistic.
  The left side is new to every scorer.
- **No action follows from the result:** no head, threshold, default or listening-test pick changes. The result goes into the report as
  a check of v3's mechanism.

## Result (run 2026-12-12 23:48-23:51; the plan above was not changed except its time stamp, corrected from 23:59 to the file's creation time)

121 valid anchors, 240 anchor-partner pairs (4 pairs fell out for tempo gaps over 6 %; 6 anchors have no key and tempo draw, as in v3).
The key fault passes the filter on the right in 156 pairs, on the left in 146, on both in 102.
`results/challenge.json`, owner's check `results/challenge_check.out`.

Matched-pair wins, full input, macro of key, tempo and off, with 95 % intervals over anchors:

| | right side (v3's training side) | left side (new to every scorer) | right − left |
|---|---|---|---|
| v1 | .734 [.692, .776] | .718 [.672, .763] | +.016 [−.045, .077] |
| v2 | .748 | .746 | +.002 |
| n4 | .734 | .763 | −.029 |
| **v3** | **.810** [.770, .849] | **.802** [.761, .842] | +.008 [−.038, .055] |

Per fault, v3 and v1: right key .84 and .72, tempo .83 and .83, off .75 and .66; left key .82 and .75, tempo .86 and .73, off .72 and .67.

**Primary: v3 − v1 on the left, full input: +.084 [.047, .123]. The advantage survives.**

The difference also holds in every other setting:

| setting | v3 − v1, left | v3 − v1, right |
|---|---|---|
| level features clamped to G's | +.085 [.047, .126] | +.081 [.040, .123] |
| 4 s a side (`--sides-only` low features) | +.064 [.021, .109] | +.083 [.033, .135] |
| key faults with each side's own filter | +.105 [.068, .144] | +.076 [.037, .116] |
| key faults with no filter | +.104 [.071, .139] | +.069 [.033, .106] |
| same-era partners only | +.080 [.026, .138] | +.062 [.004, .121] |
| other-era partners only | +.088 [.033, .144] | +.089 [.036, .143] |

With 4 s a side, v3 wins .794 on the right and .772 on the left; v1 wins .711 and .708.

**Checks:**
- G and the three right-side faults reproduce v3's own valid rows: 876 rows, identical low features, scores within .0005 (max .00041).
- Levels: the fault versions differ from G by .02-.06 dB over 3.9 s on average. Over the 0.4 s next to the seam they differ by .4 dB (1.3 dB
  for `off`, whose audio at the seam changes). Clamping the level features moves the macro win rates by .014 at most and does not
  change the conclusion.
- **Owner's check, as widened after the round-2 review:**
  - It recounts, from the stored scores, every win rate, macro and difference to v1 in all five tables: key rules both, own and all,
    and the same-era and other-era partners.
  - It redoes the primary interval with another seed and 4,000 draws: [.047, .124].
  - It scores all 1,680 rows (G and faults) for v1 and v3 with all three inputs through `score_cuts.network_score`, rebuilding the
    clamped features itself. Every check gives identical values.
  - Its first version recounted only the primary table and scored only the 240 G rows.

**Reading:**
- v3's better detection of key, tempo and beat faults between two recordings is not only a right-side cue. It persists when these
  synthetic partner faults are moved to the left, with level features clamped, and with partners from the same or the other era.
- "New to every scorer" means new for faults between two recordings. v1's within-recording key and tempo faults already sit on
  either side.
- This is not proof of side or processing invariance: there is no equivalence test, and the stretch sizes are symmetric around the
  tempo match rather than equal. (Wording narrowed after the round-2 review.)
- It also holds with 4 s a side, the m2a format.
- It is still a synthetic test on Music4All valid anchors. It says nothing about listeners, and it does not show that v3 ignores timbre.
- The right-side v3 numbers are mildly optimistic, because those valid rows chose v3's epoch.
