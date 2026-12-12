# Module 1 seam scorer: what to use and how (2026-12-12)

For teammates who want to score seams (Module 2 picker, Module 3 reranker). Questions: ask the Module 1 owner.

## In short

- **Do not use the 12/05 pilot** (`research/2026-12-05/module1-real-pilot`, the only scorer on GitHub before today). It was trained on
  18 clips from the 2010s, its only bad seams were a skip and half a beat, and on D3 it learned a loudness shortcut. Your guide
  (`MODULE1_GUIDE.md` on the team Drive) was written for that pilot.
- Use **`tools/score_cuts.py`**: it takes the `cuts.jsonl` your guide asks for and writes `scores.csv`. The default scorer is the one named in
  `models/default.txt` (chosen by the pre-registered gates below); `--also v1` adds the listening-test scorer as a second column.
- `--beat` adds the strict beat rule (one beat grid at one tempo must run through the seam). The networks do not hear half- or double-time
  seams well; ACE-Step makes them often. Use the rule as a gate before ranking.

```
python tools/score_cuts.py --cuts cuts.jsonl --out scores.csv --also v1 --beat
# cuts.jsonl rows: {"id": "...", "wav": "path.wav", "t": 4.0}   (seam time in s; any sample rate; >= 8 s of audio on each side)
# scores.csv:      id, score, v1, rms_jump_db, rhythm_break, beat_ok, note    (higher score = more natural continuation)
```

Needs a CUDA GPU, torch, transformers, librosa, soundfile, and for `--beat` Beat This! (CPJKU/beat_this, installed as its README says).
MERT-v1-95M is read from the Hugging Face hub (revision `12af15fe…`) when there is no local copy. Scores compare seams scored by the same
scorer; they are not probabilities. `rms_jump_db` is the signed level step at the seam (dB, the 0.4 s after the seam against the 0.4 s
before it, the 25 ms fade left out); `rhythm_break` > 2 means the beat grids before and after the seam do not line up (`beat_ok` = 0).

## What the scorers are

| Scorer | Date | Trained on (Music4All, 1,152 recordings, 1960s-2010s, all eras) | Note |
|---|---|---|---|
| pilot | 12/05 | 18 clips, skip / half beat | obsolete |
| **v1** | 12/07 | inside one recording: 5 or 7 beats skipped, half a beat, 1/4-3/4 beat late, key jump 1-6 semitones, tempo jump 5-12 %, level step 3-8 dB, gap, fade; plus *another recording* matched for key, tempo, level and beat as a bad seam | the listening test's scorer (picks frozen 12/08 and 12/10) |
| v2 | 12/12 | v1 without the "another recording" rows | not adopted (its own rule) |
| n4 | 12/12 | v1 without the other-era "another recording" rows (your guide's N4: another song of the same era stays a bad seam) | comparison |
| **v3** | 12/12 | v2 plus faults **between two recordings**: another recording, matched and in time, is a good seam; the same recording in another key, at another tempo or off the beat is a bad one | see results |

Why v3. Every project seam joins two recordings (generated A, real B). v1 learned "the same recording goes on", so it rewards an A that
sounds like B; Module 3 counts that as era leakage, and your guide's G6 forbids it. In v3 both seams of every training contrast join the
same two recordings, so sounding like B cannot help; half of the partners come from the other era, so era contrast sits on good seams.

Every seam, good or bad, generated or real, is read the same way (24 kHz mono, 4 s a side, 25 ms fade at the seam, MERT layer 4 over both
sides in one 8 s pass and over each side alone, 15 low features with signed and absolute level steps). A generated seam gets the same
25 ms fade before scoring (so did the pilot in `m1_d3.py`), so training and use see the same render; the price is that the fade hides a
click right at the seam (level steps and gaps are still seen). The joint 8 s pass runs on the cut audio itself, not on a longer clip, so
no side "sees" a true continuation it should not.

## Results (pre-registered gates, `research/2026-12-12/scorer-v3/PLAN.md`)

Frozen 2026-12-12 21:56 and evaluated once on data no scorer was trained or tuned on: the FMA era set's test split (597 clips, three
eras, artist-disjoint, D3 artists removed), D3 (24 songs x M0 / M1 / M8 x 5) and the 256 modern takes of our listening batch.
Every scorer passes 3 of the 5 gates; the plan's tie rule (fault detection on FMA) makes **v3 the default**. It is not a scorer that
passed everything.

| | v1 | v2 | n4 (your N4) | **v3** |
|---|---|---|---|---|
| T1 faults on FMA, AUC macro of 9 kinds | .705 | .706 | .706 | **.728** |
| &nbsp;&nbsp;inside one recording (key, tempo, beat, level, skipped beats, half beat) | .770 | .770 | .769 | .766 |
| &nbsp;&nbsp;**between two recordings** (key, tempo, beat between A and B) | .575 | .578 | .579 | **.653** |
| T2 era fairness: spread of the per-era macro (pass <= .05) | .040 | .036 | .034 | .053 (fail) |
| T3 D3: natural cut inside A beats the real seam, M0 / M1 | 1.00 / .98 | .96 / .93 | 1.00 / .98 | .95 / .88 |
| T3 D3: M1 seam beats M0 seam, raw / B at A's level | .625 / .575 | .508 / .475 (fail) | .600 / .525 | .517 / .508 |
| T4 rewards A for sounding like B? EQ toward B wins (pass <= .60) | .76 (fail) | .55 | .74 (fail) | **.48** |
| &nbsp;&nbsp;batch rho with Module 3's tone-balance RRI (pass < .20); D3 rho | .22 (fail); .09 | .08; .03 | .16; .05 | .11; -.06 |
| T5 shortcuts (artifact-only .50, low features only .59, level-matched drop) | pass | pass | pass | pass |

T1 fails for every scorer: on FMA, the 1/4-3/4 beat offset (about .71), skipped beats (v3 .65, v1 .71) and the between-recording kinds
(v3 .60-.70) are below the planned floors. On v1's own Music4All test split the between-recording macro is .67 for v1 and .81 for v3,
with the within-recording macro unchanged (.86).

What this means for you:
- **v3 is the only scorer that keeps natural cuts above real seams (T3) and does not reward A for sounding like B (T4).** n4 (your guide's
  N4) still scores the EQ-toward-B version higher in 74 % of pairs, so "another song of the same era" as a negative does not stop that push.
- v3 hears key, tempo and beat faults between A and B better than v1, the faults every project seam can have. It hears skipped beats
  worse (.65 vs .71), and faults in pre-2000 songs a little worse (.73 vs .77-.79 for later eras).
- No scorer tells a key-matched other recording from a key-clashing one well (.53-.59, Music4All test). Harmony is not solved here.
- Gate with `--beat` first: on D3's real seams the beat rule passes 14 % of M0, 51 % of M1 and 59 % of M8 candidates.
- Your `seam_z` and `seam_dB` put natural cuts above real seams too (.79-.90), and `seam_z` prefers M1 over M0 (.79): it rewards the
  timbre match that Module 3 counts as leakage (see below).
- Every number, with intervals: `research/2026-12-12/scorer-v3/results/evaluation.json` (summary in Chinese: `EXPERIMENT_RESULTS.md`).
  An independent recomputation of every gate and a round trip of `score_cuts.py` against the evaluation (max difference .0003)
  are in `research/2026-12-12/scorer-v3/RUN_NOTES.md`.

## What it does not do

- **Timbre mismatch is not a bad seam here.** It is where Module 2 (fit the join) and Module 3 (no era leak) disagree. Keep `seam_z`
  (MFCC jump) and `seam_dB` (level step) as separate, visible numbers and decide their weight as a team.
- Agreement with listeners is not shown yet: on 44 earlier choices between ACE-Step takes of the same B, no scorer did better than chance.
  The listening test of 12/15-19 tests v1's frozen picks; your guide's G5 (m2a pool) would test the default scorer.
- Training data are Music4All previews (research use); the FMA era set and D3 were used only as test data.
