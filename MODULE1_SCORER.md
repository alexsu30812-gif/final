# Module 1 seam scorer: what to use and how (2026-12-12, updated 12/18)

For teammates who want to score seams (Module 2 picker, Module 3 reranker). Questions: ask the Module 1 owner.

## In short

- **Do not use the 12/05 pilot** (`research/2026-12-05/module1-real-pilot`, the only scorer on GitHub before today). It was trained on
  18 clips from the 2010s, its only bad seams were a skip and half a beat, and on D3 it learned a loudness shortcut. Your guide
  (`MODULE1_GUIDE.md` on the team Drive) was written for that pilot.
- Use **`tools/score_cuts.py`**: it takes the `cuts.jsonl` your guide asks for and writes `scores.csv`. The default scorer is the one named in
  `models/default.txt` (chosen by the pre-registered gates below); `--also v1` adds the 12/07 scorer as a second column.
- `--beat` adds the strict beat rule (one beat grid at one tempo must run through the seam). The networks do not hear half- or double-time
  seams well; ACE-Step makes them often. With 8 s a side the rule can gate a ranking, but in the final system use it to flag Module 3's
  pick rather than to filter (section *One take per B*: the D3 integration result). The rule also fails about 30 % of natural cuts
  in real music (597 FMA songs, 12/18), with 8 s a side as with 4 s, and the natural cuts inside A on D3 (28 % with 8 s a side, 26-36 %
  with 4 s): treat `beat_ok` = 0 as a reason to listen, not as a rejection. `beat_p` (12/18) says how unusual the break is; section
  *How much to trust a beat flag*.
- To pick one take per B, from these scores alone or together with Module 3's numbers, use **`tools/pick_takes.py`**
  (section *One take per B* below).

```
python tools/score_cuts.py --cuts cuts.jsonl --out scores.csv --also v1 --beat
# cuts.jsonl rows: {"id": "...", "wav": "path.wav", "t": 12.0}   (seam time in s; any sample rate; >= 8 s of audio on each side)
# scores.csv:      id, score, v1, rms_jump_db, rhythm_break, beat_ok, beat_p, beat_window, mode, note   (higher score = higher learned seam score, not a calibrated naturalness rating)
```

A cut with less than 8 s of audio on either side (with `--beat`, also at the 32 kHz the beat rule reads) is skipped, and its `note`
says why. Module 2's 24 s demos (seam at 12 s) fit. The 12 s
m2a clips (seams at 4 and 8 s) do not: give the scorer longer clips, or add `--sides-only` (next section). With `--beat --beat-short`
(12/18), a cut with 4 to 8 s on a side, typically B going back into a short outro, gets the beat rule alone and no seam score
(`note`: "beat rule only ..."). It is read on exactly 8 s before and 4 s after the seam when 8 s come before it, else 6 s a side, else
4 s a side: always a window measured on real music below, named in `beat_window`. Every other cut is scored as before, and in
`pick_takes.py` such a cut only flags: it cannot change a pick.

Needs a CUDA GPU, torch, transformers, librosa, soundfile, and for `--beat` Beat This! (CPJKU/beat_this, installed as its README says)
and `models/beat_reference.json` (in the repository since 12/18). Read `scores.csv` and `picks.csv` by column name: 12/18 added columns.
MERT-v1-95M is read from the Hugging Face hub (revision `12af15fe…`) when there is no local copy. Compare only seams scored by the same
scorer in the same mode (the `mode` column: full or sides-only); scores are not probabilities. `rms_jump_db` is the signed level step at the seam (dB, the 0.4 s after the seam against the 0.4 s
before it, the 25 ms fade left out); `rhythm_break` > 2 means the beat grids before and after the seam do not line up (`beat_ok` = 0).

## Short clips: `--sides-only`

With `--sides-only`, every cut of the run is scored from its two 4 s sides alone, so 4 s a side is enough. This is the path the scorer
already takes for music without a steady beat: the beat's phase gap and tempo step take their training means, and the chroma compares
half a second. Checked on D3's 360 real seams against the full 8 s context
(`research/2026-12-12/scorer-v3/results/sides_only_check.out`; the CLI in this mode writes the same scores, max difference .0003,
`sides_cli_check.out`):

| D3, 360 real seams | v1 | v3 |
|---|---|---|
| Spearman, sides-only against full context | .985 | .934 |
| same top take among one song's 5 takes (72 groups) | 89 % | 63 % |
| T3 natural cut inside A > real seam, M0 / M1: sides-only (full context) | .99 / .97 (1.00 / .98) | .85 / .89 (.95 / .88) |
| T3 M1 seam > M0 seam, raw / level-matched: sides-only (full context) | .625 / .550 (.625 / .575) | .458 / .450 (.517 / .508) |

v1 hardly changes. v3 does: it picks a different take in about a third of the groups, and its M1-over-M0 numbers drop below .50, so it
would fail T3 in this mode. In the paired check below, with 4 s a side, v3 preferred the in-time, in-key version of the same two
recordings in 77-79 % of matched pairs (v1: 71 %), but only 66 % for beat offsets on the left. Matched pairs give no threshold and no
false-rejection rate. So with 12 s clips use v3 as an exploratory diagnostic: let it flag takes for a listen, next to the v1 column,
the beat output and the level step; do not reject takes automatically on it, and do not replace your ranking with it. Prefer 8 s a
side. `--beat` then also reads only 4 s a side, which makes the beat rule noisier, not just stricter: on D3 its decision differs from the
8 s decision for about one cut in five, in both directions. Natural cuts inside A pass less often (.64-.74 against .72-.83), real M0
seams pass more often (.22 against .14), M1 and M8 seams a little less often (`research/2026-12-12/scorer-v3/results/beat_sides_check.out`).

## One take per B: `tools/pick_takes.py`

The merged pipeline's last step. For each B it keeps the takes that pass the beat rule, then ranks them by the seam score and, if you
give them, by Module 3's numbers. The seam score does not judge era or harmony with B (between two recordings v3 tells harmony apart
only at about .55), so those come from Module 3. In our proxy test it did not favour a take for sounding like B (the same take EQ'd
toward B wins .48 for v3, .76 for v1), so it should pull against Module 3's era numbers less than v1 would; that is a proxy test, not a
listener result (*Limits* below).

```
python tools/score_cuts.py --cuts cuts.jsonl --out scores.csv --beat      # cut ids "B/take", or "B/take@in" and "B/take@out"
python tools/pick_takes.py --m1 scores.csv --rank score --out picks.csv    # the seam alone
python tools/pick_takes.py --m1 scores.csv --m3 m3.csv --m3-id "{b_id}/{take}" \
       --rank score harmony_rri years_older --lower years_older --weight score=1 harmony_rri=1 years_older=1 --out picks.csv
```

- For each B:
  - A take is out if one of its cuts was skipped or if it lacks a ranked number.
  - With 8 s a side and `--beat`, a take stays only if every seam passes the beat rule. If none does, all stay and `b_note` says so.
  - Each ranked column ranks the takes that are left (1 = best; ties share the mean rank), and the lowest weighted mean rank wins.
- It averages ranks, not raw values, so the units do not matter (the seam score is in SDs, harmony RRI runs 0-1, era is in years).
  Module 2's v2 judge already averages ranks this way. The weights are a team decision.
- A take with two seams is as good as its worse seam, over the seams that have a seam score. A seam that got the beat rule alone
  (`--beat-short`) never gates or ranks: it fills `short_rhythm_break`, `short_beat_ok`, `short_beat_p` and `listen` only, so the picks
  are the same as with that cut left out. A take with no scored seam is out.
- `--m3` holds one row per take. `--m3-id` names the column that holds "B/take", or builds the id from columns. Module 3's reranker
  score can go in as one column (`--rank score m3_score`), or harmony and era can go in separately.
- With `--sides-only` scores (4 s a side) the tool refuses to rank by the seam score or the beat rule (previous section). There is no
  gate, but both are still written out so that you can listen to the flagged takes.
- `picks.csv` lists every take with picked, place, status (picked, kept, or out and the reason), mean rank, and each ranked value
  and its rank.
- Checked with `tools/test_pick_takes.py` (75 checks on made-up files, among them that beat-only cuts cannot change a pick) and
  `tools/test_score_cuts.py` (43 checks of the `--beat-short` window, full or short at both sample rates, and `beat_p`). On our 32 listening-batch seams, `--rank score` picks the same
  takes as the pipeline definition the listening test uses.

**What the integration analysis supports (D3, 12/17): flag, do not filter.** On D3 M1 (24 songs, 5 takes each, the in-join only), letting
the beat rule filter before Module 3's pick changed 4 of 24 picks and cost 0.52 model years of era on average (95 % interval -1.36 to
+0.07; the budget set before the run was 0.5); chord progression showed no clear average change (+.001, -.052 to +.064). The rule also flags 28 % of the natural cuts inside
generated A (the limit set before the run was 20 %), and about 30 % of natural cuts in real music (12/18), so it is not trustworthy
enough to throw takes away automatically. In the final
system Module 3 picks, and Module 1 flags a pick whose seam fails the beat rule, for a listen:

```
python tools/pick_takes.py --m1 scores.csv --m3 m3.csv --m3-id "{song}/{cand}" --rank m3_score --no-gate --out picks.csv
```

- `scores.csv`: `tools/score_cuts.py --beat` with 8 s a side; cut ids `song/candK@in`. To check B going back into the outro too, add
  `song/candK@out` rows (t = where the outro starts) and run with `--beat-short`, so that an outro of 4 to 8 s gets the beat rule
  alone; without `--beat-short`, leave out `@out` rows with less than 8 s after t, or the take is put out.
- `m3.csv`: one method's rows of Module 3's `rerank_cands.csv`, with a column `m3_score = rri_sel - older` (Module 3's reranker
  score; `older` is already max(0, -shift_ft) / 10).
- In `picks.csv` the picked row has `listen` = 1 when a seam fails the beat rule, and `b_note` says how many other takes pass (or
  that a beat-only seam fails). On D3, 10 of 24 picks are flagged; 4 of those have another take that passes. Listen first to the flagged
  picks with the lowest `listen_p`: the lowest `beat_p` over all their seams, `short_beat_p` included (written out only, never ranked).
- D3 is development data (M1 takes, the in-join only, era judged by a model); the same check on it2 needs D5. Analysis code:
  `research/2026-12-16/integration/`.

## How much to trust a beat flag (12/18, exploratory)

The beat rule (`rhythm_break` over 2) was measured on natural cuts in 597 real songs: the FMA test songs that v3's evaluation used (one
cut each, on an estimated beat or part of a beat after one; the threshold was never tuned on them), with the same faults as v3's tests,
and on D3 M1. An earlier check on other real music found 18 % at 4 s a side (`tools/published_measures.py`); on FMA it is 32 %. Code
and numbers: `research/2026-12-18/experiments/` (`beat_windows.py`, `beat_windows.json`, `beat_groups.json`). Before the run, a window
was to count as usable only if natural cuts fail there at most 10 % of the time; every window failed that (.30 to .32), including the
8 s a side in use. `--beat-short` was added after seeing this, as an opt-in flag that never filters; it is not a passed recommendation.

| seconds read before, after the seam | 8, 8 | 6, 6 | 4, 4 | 8, 4 |
|---|---|---|---|---|
| FMA natural cuts that fail (unedited music) | .30 [.27, .34] | .31 | .32 | .32 |
| FMA beat faults that fail (half beat, 1/4-3/4 beat late, tempo step, skip) | .81 | .79 | .75 | .79 |
| AUC of `rhythm_break`, natural against each of those faults | .84-.88 | .83-.86 | .80-.82 | .82-.85 |
| D3 M1: the real in-join (A into B) | .49 | .45 | .52 | .44 |
| D3 M1: natural cuts inside generated A | .28 | .35 | .36 | .36 |
| D3 M1: B going back into the outro | .62 (85 cuts) | .59 | .60 | .61 (all 120) |

- About 30 % of natural cuts in real music fail the rule, more in pre-2000 songs (.42) than later (.26), more in Experimental (.42, 123 songs) and
  Jazz (.50, only 14 songs) tracks, a little more at section boundaries (.34) than inside sections (.27) (`beat_groups.json`). The 28 % inside generated A is about the same rate, so
  it does not show that ACE-Step's beat is unsteady; the real in-join (.49) and the way back into the outro (.61) fail more often.
- Larger breaks are rarer among natural cuts. Over 15 (beat_p about .04 at 8, 8): FMA natural cuts .04, D3 in-joins .11, D3 cuts
  inside A .00, the way back into the outro .11; over 8, the synthetic beat faults keep .61 against .10 for natural cuts. No listener
  has rated these sizes. `beat_p` puts every seam on this scale: a smoothed upper-tail rank, (1 + the FMA natural cuts at the same
  window that break at least as much) / 598. It is 1 for no break, about .5 for a small break, and only its low end says much; it is
  not the probability of a bad join. It does not change `beat_ok`, which stays the rule the listening test froze.
- Reading 4 s a side or 4 s after the seam gives similar rates on natural cuts in real music (.32 against .30) and catches a few fewer
  synthetic beat faults (.75-.79 against .81). On generated audio 4 s a side raises the flags inside A (.28 to .36).
- Our "matched" other-recording seams (another song moved to the same key and tempo and cut in time) fail the rule 76 % of the time,
  perhaps because matching tempo and phase from estimated beats is rough (not tested on its own). v3 was trained with seams built the
  same way from Music4All as good seams; these FMA ones are test data only.
- The comparisons with D3 are rough: FMA cuts sit on or near estimated beats while D3 joins are fixed splices, FMA was read from 24 kHz
  and D3 from 32 kHz decodes, genres, eras and generated against recorded audio differ, and real music can change tempo by itself.
  The outro row also changes songs between windows (85 cuts in 17 songs at 8, 8; 120 in 24 at 8, 4).
- These are synthetic faults and a tracker, not listeners; the listening test asks listeners.

## What the scorers are

| Scorer | Date | Trained on (Music4All previews; anchors 768 train / 128 valid / 256 test; 1960s-1990s and 2010s, no 2000s) | Note |
|---|---|---|---|
| pilot | 12/05 | 18 clips, skip / half beat | obsolete |
| **v1** | 12/07 | inside one recording: 5 or 7 beats skipped, half a beat, 1/4-3/4 beat late, key jump 1-6 semitones, tempo jump 5-12 %, level step 3-8 dB, gap, fade; plus *another recording* matched for key, tempo, level and beat as a bad seam | the first listening design's scorer (12/08-12/11; replaced on 12/15 before any formal answer) |
| v2 | 12/12 | v1 without the "another recording" rows | not adopted (its own rule) |
| n4 | 12/12 | v1 without the other-era "another recording" rows, so another song of the same era stays a bad seam. An ablation inside v1's recipe, inspired by your guide's N4; not your full guide (other data, transforms, features and training) | comparison |
| **v3** | 12/12 | v2 plus faults **between two recordings**: another recording, matched and in time, is a good seam; the same recording in another key, at another tempo or off the beat is a bad one | see results |

Why v3. Every project seam joins two recordings (generated A, real B). v1 learned "the same recording goes on", so it rewards an A that
sounds like B; Module 3 counts that as era leakage, and your guide's G6 forbids it. In each new v3 contrast the good and the bad seam join
the same two recordings, one in time and one with a musical fault, so the added partner contrasts reduce the direct identity shortcut
(v1's rows inside one recording stay). Half of the partners come from the other era, so era contrast sits on good seams.

Every seam, good or bad, generated or real, is read the same way (24 kHz mono, 4 s a side, 25 ms fade at the seam, MERT layer 4 over both
sides in one 8 s pass and over each side alone, 15 low features with signed and absolute level steps). A generated seam gets the same
25 ms fade before scoring (so did the pilot in `m1_d3.py`), so training and use see the same render; the price is that the fade hides a
click right at the seam (level steps and gaps are still seen). The joint 8 s pass runs on the cut audio itself, not on a longer clip, so
no side "sees" a true continuation it should not.

## Results (pre-registered gates, `research/2026-12-12/scorer-v3/PLAN.md`)

Frozen 2026-12-12 21:56 and evaluated once; the default was then picked by the plan's fixed rule. The FMA era set's test split (597 clips,
three eras, artist-disjoint, D3 artists removed) and D3 (24 songs x M0 / M1 / M8 x 5) were used here for the first time. The 256 modern
takes of our listening batch were not new: they informed the earlier v2 analysis, so their numbers are a check, not a fresh confirmation.
Every scorer passes 3 of the 5 gates; the plan's tie rule (fault detection on FMA) makes **v3 the default**. It is not a scorer that
passed everything.

In one paragraph: replacing identity negatives with between-recording musical contrasts improved the FMA partner-fault macro AUC from .575
to .653 and reduced the preference for the EQ-toward-B version from .762 to .484. v3 passed three of five pre-registered point-estimate
gates and became the default through the fallback tie-break. It failed the fault-detection and era-spread gates; general harmonic
compatibility and agreement with listeners are not established. In a frozen-head synthetic challenge on validation anchors, its
advantage over v1 persisted for left-side partner faults: +.084 macro matched-pair wins, 95 % anchor-bootstrap interval [.047, .123].
This weakens an explanation tied only to the right side, without establishing processing or timbre invariance.

| | v1 | v2 | n4 (N4-inspired) | **v3** |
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

Every AUC is pooled, as for v1: all good seams of a kind against all bad seams of it (on Music4All both renders together; FMA has the
clean render only). It is not the share of same-anchor pairs that the right continuation won.

T1 fails for every scorer. On FMA the 1/4-3/4 beat offset is below its .80 floor for all four (.70-.72), and so is the tempo jump for
v1, v2 and n4 (.78-.79; v3 .82 passes). Skipped beats are below .70 for v2 (.68), n4 (.6999) and v3 (.65); v1 passes (.71). The three
between-recording kinds are below .70 for all four (v1 .53-.60, v3 .60-.70). On v1's own Music4All test split the between-recording macro
is .67 for v1 and .81 for v3, with the within-recording macro unchanged (.86).

What this means for you:
- **v3 alone passes both the full T3 and the full T4 gate (point estimates).** v2 also passes T4 and the natural-cut part of T3; it fails
  T3 only on the level-matched M1/M0 comparison (.475). v3's own M1-over-M0 numbers (.517 [.41, .63]; .508 level-matched) pass the rule
  without showing a reliable preference for M1.
- n4, the N4-inspired ablation, still scores the EQ-toward-B version higher in 74 % of pairs: inside v1's recipe, keeping same-era other
  songs as bad seams does not stop that push. This does not test your complete guide.
- v3 hears key, tempo and beat faults between A and B better than v1, the faults every project seam can have. It hears skipped beats
  worse (.65 vs .71), and faults in pre-2000 songs a little worse (.73 vs .77-.79 for later eras).
- No scorer tells a key-matched other recording from a key-clashing one well (.53-.59, Music4All test). Harmony is not solved here.
- On D3's real seams (8 s a side) the beat rule passes 14 % of M0, 51 % of M1 and 59 % of M8 candidates. Since 12/17 it flags rather
  than filters (section *One take per B*); with 4 s a side it is noisier on generated audio (short-clip section).
- Your `seam_z` and `seam_dB` put natural cuts above real seams too (.79-.90), and `seam_z` prefers M1 over M0 (.79). Why is not shown:
  its correlation with how close A's tone balance is to B's (D3) is .09 [-.03, .22], and no EQ test was run on it. Their level-matched
  M1/M0 numbers in `evaluation.json` are copies of the raw ones and are withdrawn (`research/2026-12-12/scorer-v3/RUN_NOTES.md`).
- Numbers: `research/2026-12-12/scorer-v3/results/evaluation.json` (summary in Chinese: `EXPERIMENT_RESULTS.md`). D3 and batch results
  have song-bootstrap intervals; FMA and Music4All numbers are point estimates. An independent recomputation of every gate and a round
  trip of `score_cuts.py` against the evaluation (max difference .0003) are in `RUN_NOTES.md`.
- Two outside reviews (Codex, 12/12 and 12/13) agreed with every gate decision and the default and asked for the corrections in this
  version (`research/2026-12-12/scorer-v3/refine-logs/round-1-review.md`, `round-2b-review.md`). The second one also recommends the
  short-clip use above: a diagnostic that flags takes for a listen, not an automatic filter.

## Check after the review: is v3's gain tied to the side it was trained on?

Every between-recording fault in v3's training sits on the right side, so its gain could have come from a right-side processing cue.
The outside review suggested a check, run 12/12 night with frozen heads on the valid split only
(`research/2026-12-12/scorer-v3/CHALLENGE.md`, plan written before the run).

- **Construction:** for each of 121 anchors and its two partners (240 pairs), one good seam and six faulted ones. Each faulted seam has a
  key, tempo or beat fault on one side only, the other side being the good seam's own audio. Every side goes through the same
  stretcher with a move of the same size (around the partner's tempo match, so stretch sizes are symmetric, not equal); levels are
  matched over 4 s.
- **Measure:** how often the good seam scores above its faulted twin.

| matched-pair wins (key, tempo, beat; 95 % intervals over anchors) | fault on the right (v3's training side) | fault on the left (no between-recording fault sat here in training) |
|---|---|---|
| v1 | .73 [.69, .78] | .72 [.67, .76] |
| **v3** | **.81** [.77, .85] | **.80** [.76, .84] |
| v3, 4 s a side (`--sides-only`) | .79 | .77 |

- **Result:** v3 − v1 on the left side is +.084 [.047, .123], so the gain is not only a right-side cue: it persists when these
  synthetic partner faults are moved to the left. It also holds with the level features clamped, with 4 s a side, and with same-era
  and other-era partners alike.
- **Limits:**
  - This is not proof of side or processing invariance. v1's within-recording key and tempo faults already sit on either side.
  - It is synthetic, on the valid anchors that already chose the epochs.
  - It does not show that v3 ignores timbre.

## Your guide's gates (G1-G6) against these results

| Guide | What we measured | v3 |
|---|---|---|
| G1 fault AUC: >= .80 key / tempo / level, >= .70 jump | Our versions of these faults on FMA test (sizes and constructions differ from yours): key .81, tempo .82, level .88; skipped beats .65 (closest to your N1); N4 left out on purpose (next section) | partial, analogous coverage: key, tempo, level pass; the jump fails |
| G2 not a shortcut | FMA: artifact-only .50; low-only .59 against v3 .73 (+.13). Both sides RMS level-matched (not LUFS): the macro without the level-step kind drops -.003; with it about .04, because matching removes a level step by construction | our modified T5 passes; your literal G2 (LUFS) was not run |
| G3 era-fair (within .05) | FMA per-era fault macro: spread .053 (pre-2000 .73, 2000s .79, 2010s .77). Your second criterion, mean good-seam score per era, was not measured | fails on the spread by .003; the rest untested |
| G4 natural cut and M1 > M0 on D3 | 8 s a side: .95 / .88 against your .75 / .55; M1 > M0 .517 [.41, .63], level-matched .508. With 4 s a side M1 > M0 drops to .46 / .45 | pass with 8 s a side (point estimates; M1 is not reliably preferred); not with 4 s |
| G5 agrees with listeners on m2a pairs (>= .65 and better than `seam_z` and `seam_dB`) | not run: the m2a pairs are on the server | open: needs P3's 40 pairs |
| G6 does not push era | tone-balance proxies instead of the era model: EQ toward B wins .48; rho with tone-balance RRI .11 (batch), -.06 (D3) | proxy evidence only; your era-model test (P3) not run |

Not done from your guide: training on the FMA era set, InfoNCE, the learnable layer mix and a `train.py` for the server. FMA was used
only as test data (and, since 12/18, as the reference for `beat_p`). Your interface works with one change: `--scorer v3` (or `v1`) where your guide says `--ckpt best.pt`; `scores.csv`
has your `id,score` columns first, then extra ones.

## What it does not do

- **Timbre mismatch is not a bad seam here; this is a design choice for now.**
  - In a cross-era join a change of sound can be intended (B is meant to sound old), and Module 3 counts A moving toward B's sound as
    leakage.
  - Your guide's N4 (another song of the same era as a bad seam) bundles recording identity, arrangement and timbre. Inside v1's
    recipe it kept the scorer preferring an A that sounds like B (n4: EQ toward B wins .74), which your G6 rules out. That rejects this
    recipe, not every timbre-aware score, and we have not built one.
  - The learned score is not timbre-blind either (next point).
  - Keep `seam_z` (MFCC jump) and `seam_dB` (level step) as separate, visible numbers and decide their weight as a team.
- **The tone-balance tests are proxies.** v3's training does not make it blind to timbre: every new fault is made on the right side
  (a pitch shift also changes the spectral balance, tempo matching adds processing), and matching 4 s levels leaves shorter level
  differences. v3 passed the tests; that does not prove it ignores how close A sounds to B. The paired check above shows that its
  between-recording fault advantage is not only a right-side cue; it does not test timbre.
- **Synthetic faults are not listeners.** On 44 earlier choices between ACE-Step takes of the same B, no scorer did better than chance.
  The listening test of 12/15-19 compares the pipeline's take (beat rule, then the highest v3) with a random other take of the same
  seam; results come after 12/19. It tests the seam step only, not era or Module 3's numbers. Your guide's G5 (m2a pool) would test
  the default on Module 2's clips. The D3 integration result above uses model-judged era and harmony, not listeners.
- Training data are Music4All previews (research use); the FMA era set and D3 were never used for training. D3 has since been
  development data for the integration rules and the 12/18 checks.
