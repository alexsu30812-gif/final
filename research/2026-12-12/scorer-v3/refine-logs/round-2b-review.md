# Round 2 review of scorer v3 (Codex, 2026-12-13 06:25-06:30)

**Reviewer:** Codex CLI 0.177.3, model gpt-6-astra, reasoning effort ultra, read-only sandbox, a fresh thread. 105,376 tokens.
**Packet:** `packet/round2b/`, local only.
- Redacted copies of the round-1 packet.
- The corrected documents.
- The frozen and the new `score_cuts.py` with their diff.
- The sides-only and beat checks.
- The paired partner challenge: plan, code, summary and owner's check.
- The teammates' guide.
- No audio, answers, picks or per-row scores.

This is the same review as the first round-2 attempt, which stopped on a spend cap (`round-2-review.md`), with the challenge added.

**Scores:** Problem Fidelity 8, Method Specificity 9, Contribution Quality 8, Frontier Leverage 7, Feasibility 8, Validation Focus 7
(up from 6), Venue Readiness 6.
- **Overall 7.95 / 10** (round 1: 7.90).
- **Verdict: REVISE, retaining the mechanism.** It asks for narrower claims and an explicit diagnostic-only use of the 4 s mode, not for
  retraining.

**Confirmed:**
- every frozen gate decision and the default;
- the `--sides-only` computation (the same as `score_seams`' fallback);
- the unchanged default mode;
- the beat-rule summary;
- the challenge implementation against its plan, and the primary reading (+.0840 [.0465, .1233], "survives").

No new bug that would change a result.

## Findings and what was done

| # | Finding (reviewer's class) | Action |
|---|---|---|
| 1 | Challenge wording claims side and processing invariance (wording) | `MODULE1_SCORER.md`, `CHALLENGE.md`, `EXPERIMENT_RESULTS.md`: "not only a right-side cue; it persists when the faults move to the left". Not proof of invariance. "New" means new for between-recording faults: within-recording key and tempo faults already sit on either side. Stretch sizes are symmetric around the tempo match, not equal |
| 2 | 4 s matched-pair wins read as a detector (wording) | 12 s clips: v3 is an exploratory diagnostic that flags takes for a listen. No automatic rejection, no replacement of the ranking. Matched pairs give no threshold or false-rejection rate. The weak left offset (.66) is stated |
| 3 | Beat gating with 4 s a side risks misuse (wording) | The gate advice is now tied to 8 s a side. With 4 s a side the rule fails 26-36 % of natural cuts inside A (18-28 % with 8 s), so it is a flag there |
| 4 | G1-G3 rows of the guide table overstated (wording) | G1: partial, analogous coverage. G2: our modified T5 passes; the literal LUFS G2 was not run; with the level-step kind the drop is about .04. G3: spread fails, the mean-score criterion untested. G4: 8 s only. G5: the target is stated. G6: proxy evidence only |
| 5 | Checker scope and "clamping changes nothing" (wording) | The check now recounts all five tables and scores all 1,680 rows, v1 and v3, all three inputs, through the CLI path: all pass (`results/challenge_check.out`). Clamping "moves the macros by .014 at most and does not change the conclusion" |
| 6 | Compare the same scorer and the same context mode (wording) | `score_cuts.py` writes a `mode` column (full / sides-only), and its docstring and `MODULE1_SCORER.md` say so. Both CLI checks rerun with identical scores (`results/cli_check_mode_column.out`, `results/sides_cli_check_mode_column.out`) |
| 7 | ".0004" against a maximum of .00041; "more draws" in the checker (cosmetic) | "< .0005 (max .00041)"; the checker's docstring says 4,000 draws |
| C | "Higher score = more natural continuation"; timbre exclusion read as a general impossibility (claims) | "Higher learned seam score, not a calibrated naturalness rating". The timbre bullet: a design choice for now. N4 bundles identity, arrangement and timbre, and its failure rejects that recipe, not every timbre-aware score. The learned score is not timbre-blind |
| Round-1 #3 | Beat rounding order still inconsistent (partly fixed) | Left as disclosed: the CLI keeps the listening test's raw rule (`score_seams`), the evaluation rounded. No stored D3 value lies near 2 |

**Part D, adopted:**
- Keep the frozen v3 with `--sides-only` as an auxiliary diagnostic, next to the v1, beat and level outputs.
- Use it to flag candidates for inspection, not for automatic rejection.
- No 4 s-native retraining before 12/14: it would not settle G5 or an operating threshold.
- The round-1 report paragraph stays, with the reviewer's challenge sentence added (`MODULE1_SCORER.md`).
- The listening test stays unchanged.

<details>
<summary>Raw response (packet paths shortened)</summary>

**Verdict: REVISE, retaining the mechanism. Overall: 7.95/10.** The challenge strengthens the evidence for v3’s synthetic partner-fault advantage, and the short-clip interface defect is fixed. Remaining revisions concern claims, guide-gate equivalence, and how teammates should use the 4-second mode. I found no new bug that overturns the challenge’s primary result or the frozen T1–T5 decisions.

I read only files inside this directory, opened no audio, and wrote nothing. All 11 supplied frozen code counterparts, `PLAN.md`, and calibration match their recorded hashes. I checked the code and summary arithmetic; supplied execution logs are corroboration, not independent reruns. Checkpoints, source manifests, and per-row scores are absent.

**Part A — Method assessment**

| Dimension | Score | Assessment |
|---|---:|---|
| Problem Fidelity | 8 | Still addresses the identity shortcut on joins between recordings. |
| Method Specificity | 9 | Construction, training, calibration, inference, and challenge analysis are concrete. |
| Contribution Quality | 8 | One focused contribution: musical contrasts that hold recording identities fixed. |
| Frontier Leverage | 7 | Frozen MERT with small heads is an appropriate use of the available representation and resources. |
| Feasibility | 8 | Training is complete and short-clip inference works; useful m2a deployment remains unvalidated. |
| Validation Focus | 7 | Up from 6: the paired challenge directly addresses an important round-1 weakness. |
| Venue Readiness | 6 | Credible as a scoped synthetic-mechanism study; insufficient for a general naturalness critic or validated m2a selector. |

Weighted overall: **7.95**, using the requested weights.

**Venue Readiness — IMPORTANT:** The remaining gap is from synthetic discrimination to actual candidate selection. Fix the immediate report by restricting its claims to the measured mechanism and proxies. Before claiming operational m2a selection, establish performance in the intended 4-second mode, including listener agreement and any proposed rejection threshold’s false-rejection rate.

Round-1 weaknesses that remain:

- T1 and T2 still fail. The challenge does not replace either gate.
- The key task remains chroma-selected synthetic corruption, rather than general harmonic compatibility.
- Pointwise BCE, unequal training workloads, short-window level differences, and possible level information in MERT remain.
- The artifact baseline still does not learn from the new partner contrasts.
- Listener validity and timbre invariance remain unestablished.

The right-side-only explanation is now substantially weakened: v3’s advantage survives moving the partner faults to the left. That is a meaningful improvement in validation, but does not eliminate all processing cues.

**Simplification:** Keep the learned score, beat diagnostic, and timbre/level diagnostics separately interpretable.  
**Modernization:** NONE needed before the cutoff.  
**Drift warning:** Do not turn synthetic matched-pair wins into claims of calibrated fault detection, naturalness, or side/timbre invariance.

The REVISE decision calls for narrower claims and an explicit diagnostic-only deployment decision, not automatic retraining.

**Part B — Audit findings**

The frozen decisions remain correct:

| Gate | v1 | v2 | n4 | v3 |
|---|---|---|---|---|
| T1 | Fail | Fail | Fail | Fail |
| T2 | Pass | Pass | Pass | Fail |
| T3 | Pass | Fail | Pass | Pass |
| T4 | Fail | Pass | Fail | Pass |
| T5 | Pass | Pass | Pass | Pass |

All pass three gates; v3 correctly wins the fallback tie-break with FMA macro `.7284`. Its T3 pass remains weak evidence of M1 superiority: `.5167`, CI `[.4083, .6250]`. Its batch T4 correlation interval still extends beyond `.20`.

*Round-1 findings 1–6*

| Finding | Status | Current file and line |
|---|---|---|
| 1. Copied AB_lm baseline statistics | **Fixed for reporting by withdrawal.** Not recomputed; frozen code still contains the defect. Network results/default remain unaffected. | [RUN_NOTES.md:63](packet/docs/RUN_NOTES.md:63); `code/scorer_v3.py:555`; `docs/MODULE1_SCORER.md:118`. |
| 2. Native m2a cuts skipped | **Fixed as an interface defect.** Optional 4-second scoring exists; example corrected. This does not establish m2a performance. | [score_cuts.py:103](packet/code/score_cuts.py:103); `docs/MODULE1_SCORER.md:21`; `results/m2a_smoke.out:1`. |
| 3. Beat rounding order differs | **Partly fixed.** Disclosed, with no reported current D3 effect; the computational inconsistency remains. | [RUN_NOTES.md:69](packet/docs/RUN_NOTES.md:69); `code/scorer_v3.py:589,722`; `code/score_cuts.py:149`. |
| 4. Missing FMA identity kinds | **Fixed as scope disclosure.** Historical plan remains unchanged and the deviation is recorded. | `docs/RUN_NOTES.md:67`; `docs/EXPERIMENT_RESULTS_zh.md:89`. |
| 5. Pooled AUC described as paired | **Fixed.** Current documents distinguish pooled AUC from matched-pair wins. | [MODULE1_SCORER.md:98](packet/docs/MODULE1_SCORER.md:98); `docs/RUN_NOTES.md:72`; `docs/EXPERIMENT_RESULTS_zh.md:45`. |
| 6. Training count/era coverage | **Fixed.** Correct anchor splits and missing 2000s cell stated. | `docs/MODULE1_SCORER.md:54`; `docs/RUN_NOTES.md:75`. |

For finding 3, a raw value such as `2.004` still passes the rounded evaluation rule and fails the raw CLI rule. The absence of affected D3 rows is an author-reported check; the row table is unavailable here.

*Every row of the round-1 wording table*

All seven original corrections are fixed in [MODULE1_SCORER.md](packet/docs/MODULE1_SCORER.md):

| Original wording issue | Status | Current line |
|---|---|---:|
| “Sounding like B cannot help” | **Fixed:** direct shortcut is “reduced.” | 62 |
| v3 alone passes T3/T4 | **Fixed:** specifies both **full point-estimate gates**, with v2 distinction. | 107 |
| n4 represents the complete guide | **Fixed:** N4-inspired ablation inside v1’s recipe. | 59, 110 |
| Evaluation described as wholly fresh | **Fixed:** reused batch and default selection disclosed. | 75 |
| Incorrect T1 failure enumeration | **Fixed:** v1 skipped-beat pass and other scorers’ tempo failures correctly listed. | 101 |
| seam_z preference attributed to leakage | **Fixed:** causal explanation withdrawn. | 116 |
| Every result has intervals | **Fixed:** original D3/batch intervals distinguished from FMA/Music4All point estimates. | 119 |

New challenge wording reintroduces stronger claims elsewhere; that does not undo these specific corrections.

*`--sides-only` and beat checks*

**Yes: the computation matches the fallback exactly.** [score_cuts.py:52](packet/code/score_cuts.py:52) reproduces [score_seams.py:31](packet/code/score_seams.py:31): identical rendered sides, RMS/centroid/flux, phase `.193`, tempo `0`, half-second chroma, and `with_levels`. It forces this branch for every cut.

**Yes: default scoring remains unchanged.** Without the flag, context length, rendering, encoding, ensemble scoring, and beat windows follow the frozen path. The changed skip note does not change scores. The post-fix CLI log reports the same `.0002/.0003` maximum discrepancies.

**Yes: the beat-rule numbers are accurately summarized** at `docs/MODULE1_SCORER.md:48`. [beat_sides_check.out:2](packet/results/beat_sides_check.out:2) shows changes in both directions: **146/720 decisions, 20.3% overall**, with 14–25% disagreement by group. “Not just stricter” is correct. Agreement with the 8-second rule is not itself ground-truth accuracy.

*Paired challenge*

The implementation follows the primary plan:

| Requirement | Audit |
|---|---|
| Valid split and original draws | Implemented at `code/paired_challenge.py:43,108,114`. |
| Counterbalanced sides; other side identical to G | Implemented at `:65,81`. Each faulty version reuses G’s opposite waveform. |
| Balanced processing and 4-second levels | Same processing function/call count; prescribed pitch/tempo perturbations are symmetric. Right RMS targets the natural continuation; left faults target G-left (`:65,75`). |
| Key filter | Separate left/right tests; primary uses their intersection (`:78,193`): 102 key pairs, versus 240 tempo/off pairs. |
| Matched-pair wins | Each fault compared with its own G; ties count half (`:188,203`). |
| Anchor bootstrap | Shared 10,000 anchor resamples preserve pairing across scorers and fault types (`:207,225`). |
| Primary reading | Correctly selects left/full/both-filter v3−v1 and tests whether the lower interval bound exceeds zero (`:256`). |

Source: [paired_challenge.py](packet/code/paired_challenge.py).

**The registered reading rule is applied correctly:** `+.0840`, CI `[.0465, .1233]`, therefore **“survives.”**

One processing qualification matters: partner rates are `match × exp(±tempo)`. They are symmetric around tempo matching, not necessarily equal in absolute stretch magnitude. This does not invalidate the primary comparison, but “same processing” cannot mean identical artifact distributions.

The owner’s check is useful but narrower than some descriptions:

- [challenge_check.py:38](packet/checks/challenge_check.py:38) recounts all scorer/input/side/fault rates and macros **within the primary `all_pairs/both` tables**. It does not recount the `own`, unfiltered, or era-specific tables.
- Its primary interval is independently recomputed with another seed and 4,000 draws; `[.0467, .1237]` agrees.
- Sampling at `:94` selects indices `0,7,14,…`, which are **all 240 G rows**. It verifies v1/v3 full-input `network_score` using cached features and frames—not fault rows, other inputs, or the complete waveform CLI.
- The level output reports the 3.9-second feature difference; it is not an independent waveform-level audit.

Thus the primary check passes as claimed, but **“every win rate” needs qualification**.

*G1–G6 mapping*

The comparison is useful, but not every row represents the original guide’s test. Compare [MODULE1_SCORER.md:150](packet/docs/MODULE1_SCORER.md:150) with [the guide’s gates:139](packet/docs/teammates_MODULE1_GUIDE.md:139).

| Row | Assessment |
|---|---|
| G1 | Numbers are correct for analogous v3 tests. Original N4 is omitted, and jump/pitch/tempo constructions differ. Label this **partial, analogous coverage**, not a complete G1 evaluation. |
| G2 | **“Pass” is too strong.** RMS replaces LUFS, and the reported drop excludes `d_loud`. Say **“modified T5 passes; literal guide G2 untested.”** |
| G3 | AUC-spread failure is correct: `.0528 > .05`. The guide also requires mean positive scores per era within `.05`; that criterion is untested. Natural-era win probabilities are not that statistic. |
| G4 | Fair **full-context point-estimate** pass. It does not establish reliable M1 superiority and does not transfer to sides-only. |
| G5 | Fairly marked open. Include the actual target: agreement ≥ `.65` and better than both baselines. |
| G6 | Fairly marked as proxy evidence with the era-model test pending. Do not shorten it to an unqualified G6 pass. |

For G2, the exclusion is substantive: including all nine current T1 kinds gives an RMS-normalized macro drop of approximately **`.0393`**, versus the registered non-level drop of `−.0032`. Excluding a level fault destroyed by normalization is defensible; it must be explicit. This does **not** invalidate the preregistered T5 result.

*New issues and severity*

1. **Changes wording — challenge overclaims side invariance and processing exclusion.**  
   `docs/MODULE1_SCORER.md:142,169`; `docs/CHALLENGE.md:90`; `docs/EXPERIMENT_RESULTS_zh.md:131`.  
   Replace “does not depend on the side” and “not tied … to its processing” with: **“The advantage persists when these synthetic partner faults are moved to the left; an exclusively right-side-specific explanation is insufficient.”** No equivalence test establishes side invariance.

2. **Changes wording — short-clip discrimination becomes detector assurance.**  
   [MODULE1_SCORER.md:45](packet/docs/MODULE1_SCORER.md:45) and `docs/EXPERIMENT_RESULTS_zh.md:117`.  
   Matched-pair wins supply no absolute rejection threshold, sensitivity, or false-rejection rate. The `.77–.79` macro also hides weaker offset performance: left-side offset wins are `.6583`.

3. **Changes wording — unconditional short-clip beat gating risks misuse.**  
   `docs/MODULE1_SCORER.md:12,115`.  
   In the supplied 4-second check, **26–36% of natural-cut controls fail** the beat rule. Attach the short-context limitation directly to the gating instruction.

4. **Changes wording — G2/G3 coverage is overstated or incomplete.**  
   `docs/MODULE1_SCORER.md:151,152`, as detailed above.

5. **Changes wording — checker coverage and clamping claims.**  
   `docs/CHALLENGE.md:85,86`; `docs/RUN_NOTES.md:119`; `docs/EXPERIMENT_RESULTS_zh.md:120`.  
   Specify the checked tables and G-only CLI sample. Replace “Clamping … changes nothing” with **“does not change the conclusion.”** Values do change.

6. **Changes wording — clarify comparison conditions.**  
   `docs/MODULE1_SCORER.md:25`; `code/score_cuts.py:14`.  
   Compare the same scorer **and context mode**. Identify the mode alongside exported results.

7. **Cosmetic — precision and checker comment.**  
   `docs/CHALLENGE.md:83`, `docs/RUN_NOTES.md:118`, and Chinese summary `:119` say within/≤ `.0004`; the recorded maximum is `.00041`. Use approximately `.0004` or `<.0005`. `checks/challenge_check.py:55` says “more draws,” although 4,000 is fewer than 10,000.

**Part C — Claims as a teammate would read them**

The corrected central framing now mostly matches the evidence: failed gates are explicit, default selection is procedural, the batch is acknowledged as reused, and harmony/listener claims are restrained.

Three practical interpretations still need correction:

- **12-second clips:** The interface works, but the recommendation should be “exploratory diagnostic.” Neither the challenge nor the D3 crop smoke test establishes a reliable m2a fault filter. “Higher score = more natural continuation” at `MODULE1_SCORER.md:18` should become “higher learned seam score; not a calibrated naturalness rating.”
- **Challenge:** Preserve “survives,” but consistently use the registered **“not only a right-side cue”** interpretation. “Left side new” means this between-recording construction; within-recording key/tempo training already flips sides (`code/key_tempo_seams.py:65,89`). These are also reused validation anchors, not a new independent corpus.
- **Timbre exclusion:** Keeping timbre diagnostics separate is a defensible present design choice. However, [MODULE1_SCORER.md:163](packet/docs/MODULE1_SCORER.md:163) and `EXPERIMENT_RESULTS_zh.md:134` should not imply that penalizing any timbral discontinuity necessarily conflicts with era preservation. N4 bundles recording identity, arrangement, and timbre; its failure inside one recipe does not reject every timbre-aware approach. The learned score is not timbre-blind.

`RUN_NOTES.md:113` presents the primary result appropriately. Its needed changes are chiefly checker scope and precision. `CHALLENGE.md` needs the narrowed interpretation and “clamping preserves the conclusion” correction. The Chinese summary needs the same corrections, especially its assertion at line 131 that side independence was proved.

**Part D — Recommendation before 12/14**

**Choose (c): retain frozen v3 with `--sides-only` as an auxiliary diagnostic, alongside v1, beat, and level outputs.** Use it to flag candidates for inspection; do not introduce automatic rejection or replace the existing ranking policy on this evidence.

If choosing only between (a) and (b), prefer **(a) with that restricted meaning**. A literal hard fault filter is not yet established.

A 4-second-native variant is a reasonable subsequent experiment, but:

- matching feature context does not guarantee improved ranking;
- it requires its own training normalization, calibration, and evaluation;
- FMA/D3 have already informed decisions, so another evaluation is reused-benchmark evidence;
- it does not resolve G5 or validate an operating threshold.

The round-1 report paragraph remains appropriate. Add a narrow challenge sentence:

> Replacing identity negatives with between-recording musical contrasts improved FMA partner-fault macro AUC from .575 to .653 and reduced EQ-toward-B preference from .762 to .484. v3 passed three of five preregistered point-estimate gates and became the CLI default through the fallback tie-break. It failed fault-detection and era-spread requirements; general harmonic compatibility and listener agreement remain unestablished. In a frozen-head synthetic challenge on validation anchors, its advantage over v1 persisted for left-side partner faults: +.084 macro matched-pair wins, 95% anchor-bootstrap CI [.047, .123]. This weakens an exclusively right-side-specific explanation without establishing processing or timbre invariance.

**Keep the 12/15–19 listening test unchanged.** It evaluates v1’s frozen picks and cannot validate v3 or the sides-only deployment policy.

</details>
