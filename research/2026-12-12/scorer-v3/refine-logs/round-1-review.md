# Round 1 review of scorer v3 (Codex, 2026-12-12 22:05-22:11)

**Reviewer**: Codex CLI 0.177.3, model gpt-6-astra, reasoning effort ultra, read-only sandbox, a fresh thread (not a resumed one).
**Packet** (redacted copies, account and user names replaced): 11 code files, `PLAN.md`, the calibration, `results/` (evaluation,
reports, checks), `RUN_NOTES.md`, `MODULE1_SCORER.md` and the review request. No audio, no listening answers, no picks, no per-row scores.
The reviewer checked the code and `PLAN.md` against the freeze hashes and recomputed every gate decision from `evaluation.json`.

**Scores**: Problem Fidelity 8, Method Specificity 9, Contribution Quality 8, Frontier Leverage 7, Feasibility 8, Validation Focus 6,
Venue Readiness 6. **Overall 7.90 / 10. Verdict: REVISE, retaining the central mechanism.** Modernization: none needed before the cutoff.

**Gate decisions**: all confirmed (v1 T2 T3 T5; v2 T2 T4 T5; n4 T2 T3 T5; v3 T3 T4 T5), and so is the default (v3 by the FMA T1 macro
tie-break, .7284 against .7052 / .7061 / .7059). T3 and T4 for v3 are point-estimate passes: M1 over M0 .517 [.408, .625]; batch rho
interval [-.021, .240] reaches past .20.

## Findings and what was done

| # | Finding (reviewer's class) | Action |
|---|---|---|
| 1 | D3 AB_lm baselines: `seam_z` / `seam_dB` copied from the AB row (changes a result) | Withdrawn in `RUN_NOTES.md`; network numbers, T3 and the default unaffected; `evaluation.json` left as written |
| 2 | The guide's 12 s m2a clips (seams at 4 and 8 s) are skipped; the `t=4` example misleads (changes a result for integration) | `score_cuts.py --sides-only` added after the freeze; checked on D3 (v1 robust, v3 approximate: same top take in 63 % of groups, T3 would fail); default mode re-verified identical; example fixed |
| 3 | Beat rule rounded before thresholding in `evaluate`, raw in the CLI (boundary cases) | No stored D3 AB value within .01 of 2, so no decision differs; recorded |
| 4 | FMA lacks `b_same_era` / `c_cross_era`, though PLAN says every v1 kind (scope) | Recorded as a deviation; neither enters a gate |
| 5 | `families` is a pooled AUC, not matched-pair accuracy (wording) | Stated in `MODULE1_SCORER.md`, `EXPERIMENT_RESULTS.md`, `RUN_NOTES.md` |
| 6 | Training data described as "1,152 recordings, all eras" (wording) | Now: anchors 768 / 128 / 256, 1960s-1990s and 2010s, no 2000s cell |
| - | Teammate-facing wording (lines 33, 37, 48, 65, 70-71, 76-78 of `MODULE1_SCORER.md`) | All applied: identity shortcut "reduced", not removed; "full T3 and T4"; n4 an N4-inspired ablation; batch not fresh; T1 failures per scorer; `seam_z` leakage claim withdrawn; intervals for D3 and batch only |
| - | Limits of the mechanism: right-side-only processing, 4 s level matching, chroma-selected key contrasts, pointwise BCE, MERT level cues | Stated under "What it does not do" / 限制; not fixed |

**Not done**: the suggested frozen-head, validation-only paired partner challenge (anchor and partner fixed, fault side counterbalanced,
processing and levels balanced, matched-pair wins by side). It is a new experiment and waits for the owner's go-ahead.

**Suggested report wording** (Part D), adopted in `MODULE1_SCORER.md`: "Replacing identity negatives with between-recording musical
contrasts improved FMA partner-fault macro AUC from .575 to .653 and reduced EQ-toward-B preference from .762 to .484. v3 passed three of
five preregistered point-estimate gates and became the CLI default through the fallback tie-break. It failed fault-detection and
era-spread requirements; general harmonic compatibility and listener agreement remain unestablished." The 12/15-19 listening test
evaluates v1's frozen picks and cannot validate v3.

<details>
<summary>Raw response (packet paths shortened)</summary>

**Verdict: REVISE, retaining the central mechanism.** The reported gate decisions and selection of v3 are correct under the plan. However, v3 fails T1 and T2, two implementation/integration issues need correction, and several claims exceed the evidence.

I read only packet files, opened no audio, and wrote nothing. I independently checked that all 11 supplied code files, `PLAN.md`, and calibration match their frozen hashes, and recomputed all gate decisions from `evaluation.json`. The supplied execution logs are corroborating evidence, not an independent rerun.

**Part A: method assessment**

| Dimension | Score | Assessment |
|---|---:|---|
| Problem Fidelity | 8 | Directly addresses the identity shortcut on joins between recordings. |
| Method Specificity | 9 | Construction, training, calibration and inference are concrete. |
| Contribution Quality | 8 | One focused contribution: replace identity contrasts with musical contrasts holding recording identities fixed. |
| Frontier Leverage | 7 | Frozen MERT plus small heads is appropriate for the available data and compute. |
| Feasibility | 8 | Training completed; memory scheduling and the m2a interface remain practical limitations. |
| Validation Focus | 6 | Good controls, but processing confounds and proxy-to-naturalness validity remain unresolved. |
| Venue Readiness | 6 | A credible scoped experimental result; insufficient evidence for an invariant or listener-validated critic. |

**Weighted overall: 7.90/10**, using 15/25/25/15/10/5/5%.

For the dimensions below 7:

- **Validation Focus — IMPORTANT:** the artifact baseline does not learn from the new partner contrasts, and pooled AUC does not establish candidate-ranking performance. Fix: run the frozen-head, validation-only paired challenge described in Part D.
- **Venue Readiness — IMPORTANT:** naturalness and era invariance are stronger claims than these measurements establish. Fix: frame the contribution as reducing a measured identity-related preference while improving selected synthetic faults, with explicit failed gates and absent listener validation.

The mechanism is sound as a targeted repair. Comparing a matched partner against corrupted versions of that same partner removes the direct “different recording means negative” label shortcut. Retaining within-recording faults also preserves useful supervision.

It does **not** enforce identity or tone-balance invariance:

- Pitch changes alter spectral balance; tempo matching adds processing to the partner side. All new faults intervene on the right, allowing side-dependent processing cues.
- Matching four-second RMS does not equalize the shorter level/envelope windows used by the scorer.
- Chroma-based partner selection and the `partner_key` filter produce a selected corruption task, not a general test of harmonic compatibility.
- Training uses pointwise BCE, not a paired ranking constraint. Key-filtered units have different positive/negative ratios, while class balancing operates per folder.
- Clamping explicit level features in the EQ experiment leaves possible level information in MERT.

These limitations follow the implemented construction at [scorer_v3.py:123](packet/code/scorer_v3.py:123); they are not undisclosed implementation deviations.

**n4 is a fair ingredient ablation within v1’s recipe.** It tests retaining same-era identity negatives while removing cross-era negatives. It is not the full teammate proposal, which differs in training data, transformations, features and optimization. Different row counts and updates per epoch also make v3-versus-n4 a system comparison, not a compute-matched causal experiment.

Simplification: keep one contribution and keep the beat rule and tone-balance diagnostics separate.  
Modernization: NONE required before the cutoff.  
Drift warning: synthetic corruption detection and passing tone-balance proxies must not become claims of perceived naturalness or complete era invariance.

The REVISE decision calls for narrowing those claims and resolving the interface contract, not abandoning or automatically retraining v3.

**Part B: implementation findings**

1. **Changes a result — AB_lm baseline statistics are copied from unmodified AB.**  
   [scorer_v3.py:551](packet/code/scorer_v3.py:551) rescales the waveform for network scoring, but lines 555–558 attach the original AB `seam_z` and `seam_dB`. Their reported raw and loudness-matched comparisons are therefore identical by construction. Recompute these measures on the modified waveform, or mark those baseline AB_lm results unavailable. **Network T3 and the default decision are unaffected.**

2. **Changes a result for intended integration — native m2a cuts are skipped.**  
   [score_cuts.py:97](packet/code/score_cuts.py:97) requires eight seconds on each side. The guide specifies 12-second m2a clips with seams at four and eight seconds; neither qualifies. [MODULE1_SCORER.md:17](packet/docs/MODULE1_SCORER.md:17) repeats the incompatible `t=4` example. Require longer-context source audio or separately validate shorter-context inference before claiming drop-in m2a support. Existing D3 results are unaffected.

3. **Changes a result in boundary cases — beat decisions use different rounding order.**  
   [scorer_v3.py:589](packet/code/scorer_v3.py:589) rounds `rhythm_break` before evaluation thresholds it at 2; [score_cuts.py:134](packet/code/score_cuts.py:134) thresholds the unrounded value. A value such as 2.004 can receive different statuses. Threshold raw values consistently and round only for display. The packet does not establish that any current D3 decision changes.

4. **Changes wording/scope — FMA does not contain “every kind of v1.”**  
   [PLAN.md:38](packet/docs/PLAN.md:38) promises that coverage, but [scorer_v3.py:391](packet/code/scorer_v3.py:391) constructs the eight within-recording fault kinds and partner kinds, omitting `b_same_era` and `c_cross_era`. Record this scope deviation. Those omitted kinds do not enter T1–T5.

5. **Changes wording — `families` computes pooled AUC, not matched-pair accuracy.**  
   [scorer_v3.py:71](packet/code/scorer_v3.py:71) selects the eligible positive cohort, then compares every selected positive with every negative. Views are pooled too. This preserves the inherited v1 criterion, so I would not overturn the gates; clarify the wording at `PLAN.md:55`. These numbers do not mean “the correct continuation won this fraction of same-anchor comparisons.”

6. **Changes wording — the training corpus description overstates training count and coverage.**  
   [MODULE1_SCORER.md:28](packet/docs/MODULE1_SCORER.md:28) describes 1,152 recordings as training data and says “all eras.” The anchor allocation is 768 train, 128 valid and 256 test, covering 1960s–1990s and 2010s, without a 2000s cell (`cross_era_training.py:66`). Describe anchor splits and decade coverage; the packet does not establish an exact distinct training-recording count including partners.

The remaining principal paths match the plan:

- **Partners:** inherited same-split, other-group partners; rejection beyond 6% tempo; deterministic reuse of the key/tempo draw; correct relative moves; gain targeting the anchor’s own continuation; clean-view chroma filtering reused for the aged view; and train/valid-only anchors. See [scorer_v3.py:86](packet/code/scorer_v3.py:86). The report supports 744 train and 120 valid retained positive units per partner role.
- **Training:** architectures, seeds, train-only normalization, AdamW, 20 epochs, folder-level class balance, BCE/view-consistency loss and clipping agree with v1. The intended changes are rows, excluded kinds and validation families. See [scorer_v3.py:195](packet/code/scorer_v3.py:195).
- **FMA:** source filtering uses `split=test` and `d3_exclude=0`; partners differ in artist and era; draws follow the stated distributions. Levelled duplicates recompute waveform features after right-to-left RMS matching. The retained counts are 597 anchors, 595 partners and 458 key contrasts. Artist-disjointness relies on the absent source CSV.
- **D3:** cut locations and context checks are concrete; network AB_lm uses adjacent four-second RMS and modifies the full right context. LTAS is a level-normalized third-octave distance, not an era classifier. The strict beat rule remains separate. Exact agreement with the original `m1_d3.py` cannot be independently checked because that file is absent.
- **Evaluation/CLI:** thresholds, units, calibration and ensemble averaging match the plan. Both logistic baselines fit only v1’s within-recording train rows, with clean and aged views. CLI rendering, MERT revision/layer, head normalization and scaling agree with evaluation. [cli_check.out:3](packet/results/cli_check.out:3) reports maximum D3 discrepancies of .0002 for v3 and .0003 for v1.

The visible v3 evaluation path does not read human answers or frozen picks. Full transitive auditing is limited by the absent `listening_batch.py`; checkpoints, source manifests and per-row scores are also unavailable. The executor’s independent gate check did not refit the logistic baselines.

**Part C: gates, default and claims**

The outcomes in [evaluation.json:710](packet/results/evaluation.json:710) are supported:

| Gate | v1 | v2 | n4 | v3 |
|---|---|---|---|---|
| T1 faults | Fail | Fail | Fail | Fail |
| T2 era fairness | Pass | Pass | Pass | Fail |
| T3 natural-cut/M1 controls | Pass | Fail | Pass | Pass |
| T4 tone-balance proxies | Fail | Pass | Fail | Pass |
| T5 shortcut controls | Pass | Pass | Pass | Pass |

- **T1 — failure supported.** v3 misses `f_off` (.7136 against .80), `a_beats` (.6545 against .70), and all three partner floors: key .6982, tempo .6624, off .5973. Its Music4All within-recording macro .8555 satisfies the retention floor .8284. The between-recording improvements are real point-estimate improvements, not successful completion of T1.
- **T2 — failure supported.** v3’s era spread is .0528, exceeding .05. Its natural-era win rates all satisfy .40–.60. Thus only the spread condition fails.
- **T3 — point-estimate pass supported.** v3’s natural-cut wins are .9500 for M0 and .8833 for M1. But M1-over-M0 is only .5167, CI [.4083, .6250], and .5083 after level matching, CI [.3833, .6333]. These pass the registered rule without establishing a reliable M1 preference. v2 fails specifically at AB_lm (.4750).
- **T4 — proxy pass supported; complete invariance unsupported.** v3 has D3 rho −.0597, batch rho .1060 and EQ-toward-B wins .4844. However, its batch-rho interval [−.0210, .2404] extends beyond .20. n4 fails through EQ wins .7383; v1 fails through both batch rho and EQ wins.
- **T5 — specified controls pass.** Artifact-only macro is .4983; low-only is .5938. v3 exceeds low-only by .1346, and its levelled drop is −.0032. This rules out the tested shortcuts only. An artifact probe trained solely on old within-recording contrasts cannot exclude new partner-processing shortcuts.
- **Default — supported as a procedural choice.** All four pass three gates. Their FMA macros are .7052/.7061/.7059/.7284, so v3 correctly wins the fallback tie. This is not evidence that it passed the teammate guide or is ready to replace the existing gate; G5 remains untested.

Additional teammate-facing findings, all **changes wording**:

| Location | Required correction |
|---|---|
| [MODULE1_SCORER.md:37](packet/docs/MODULE1_SCORER.md:37) | Replace “sounding like B cannot help” with “the added partner contrasts reduce the direct identity shortcut.” Existing within-recording rows remain. |
| Same file, line 70 | Say “v3 alone passes both the **full T3 and T4 point-estimate gates**.” v2 also passes the natural-cut subtests and T4; its failure is the level-matched M1/M0 comparison. |
| Same file, lines 33 and 71 | Call n4 an “N4-inspired ablation within v1’s recipe.” Its failure does not reject the complete guide or every same-era-negative approach. |
| Same file, line 48 | Distinguish frozen evaluation from wholly fresh confirmation. The listening batch informed the earlier v2 analysis, and this evaluation selects the default under a prespecified rule. |
| Same file, line 65 | Enumerate failures accurately: v1’s skipped-beat .7080 passes .70; v1/v2/n4 also fail `f_tempo`. |
| Same file, lines 76–77 | The claim that `seam_z` prefers M1 *because of era leakage* is unsupported. Its D3 tone-closeness rho is .0944, CI [−.0250, .2181]; no causal EQ test for it is reported. |
| Same file, line 78 | Replace “Every number, with intervals” with “D3 and batch results include song-bootstrap intervals.” FMA and Music4All summaries lack intervals. |

**Part D: recommendation**

Freeze the present experimental conclusion before 12/14. Report:

> Replacing identity negatives with between-recording musical contrasts improved FMA partner-fault macro AUC from .575 to .653 and reduced EQ-toward-B preference from .762 to .484. v3 passed three of five preregistered point-estimate gates and became the CLI default through the fallback tie-break. It failed fault-detection and era-spread requirements; general harmonic compatibility and listener agreement remain unestablished.

Correct or withdraw the affected AB_lm baseline numbers, and resolve the m2a context contract before integration. The 12/15–19 listening test continues to evaluate **v1’s frozen picks**; its results cannot validate v3.

The single most useful extra-day check is a **frozen-head, validation-only paired partner challenge**. Hold anchor and partner identities fixed, counterbalance which side receives the musical fault, and balance processing exposure and actual waveform levels between good and bad versions. Report matched-pair wins separately by intervention side, without changing heads or thresholds.

If the advantage survives, the relational-musical interpretation becomes stronger. If it collapses, report sensitivity to construction or processing cues. Either outcome is useful, and neither requires test-split tuning or human answers.

</details>
