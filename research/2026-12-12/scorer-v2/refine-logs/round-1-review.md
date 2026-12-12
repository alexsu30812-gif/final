# Round 1 Review (Codex, gpt-6-astra, ultra, read-only; session 01a2672b-ec6f-7552-94d3-7e1b42043250)

**Scores**: Problem Fidelity 8, Method Specificity 6, Contribution Quality 6, Frontier Leverage 8, Feasibility 8, Validation Focus 5, Venue Readiness 5. **Overall 6.70 / 10. Verdict: REVISE.** Drift warning: NONE. Modernization: NONE (frozen MERT is appropriate).

**Main points (parsed)**
- Q1 diagnosis: the network association is real (LTAS rho .221, song-cluster CI [.116, .323], verified; arithmetic and picks verified). The pick-level excess after the beat rule is less decisive: picks 5.48 vs beat-eligible random 4.91 (excess .58, CI about [-.07, 1.17]). D2 concerns the first-run heads; D4 is confounded and its Wilcoxon ignores song clusters; D5 shows availability of identity cues, not that they are the only cause. Cleanest check: a matched-content counterfactual crossing a musical fault with a production change toward/away from B, RMS and content fixed, processing balanced.
- Q2: try the deletion model first and keep it if validation shows it is adequate. Pairwise contrasts remove the reward for identity discrimination but do not guarantee identity-invariant ranking across takes (a recording-pair offset cancels inside every pair). F2 must fix fault direction (tempo fallback >6 %, optional genre; reject perturbations that repair a mismatch), use the actual left context, define one gain/ageing policy with residual-level checks, replace the sigmoid view penalty by a raw-logit one, map pairs explicitly with macro weights, and select by matched-pair win rate. Comparing del vs v2 changes data and loss together.
- Q3: the numbers are paired win rates (not AUC); counts 241 / 247 / 256 / 85-86. Use unrounded per-anchor predictions, paired intervals, per-family reporting, one-sided noninferiority margins, raw vs beat-gated separately, partner reuse in resampling. "rho <= .05 with CI including 0" does not show neutrality: claim reduced association (paired CI of v2 - v1 below 0), neutrality only with a predeclared upper bound. Compare picks with the beat-eligible random baseline; constant scores are failures; own vs modern descriptive; LTAS is the main production diagnostic; remove the real-batch-triggered fallback; the generated set (3 songs) is a fixture and "other song" is not a fault per se. Claim known-group separation, not certified artist disjointness.
- Q4: Option A (keep v1 primary and blend-v1 frozen; register v2 as exploratory before answers; disclose the seen pick-sheet summary). Presented pairs cannot estimate the benefit of v2's own picks; that needs separately frozen v2-pick questions.
- Q5: keep the seam score free of leak/copy terms; "never reads them" must include development and selection. Harmony RRI near 1 is not a copy detector. A combined reranker cannot be validated by its own measures.
- Q6: risks: flat rankings, loss of real continuity cues, wrong F2 labels, copy preference, beat-rule dominance (2 seams with no passing modern take, 4 with one), calibration by synthetic-test logits, 4 s vs 8 s per side for the beat rule, untrained feature masking.

**Ranked action items**: (1) fix F2 direction, context and gain/ageing; (2) explicit pairs, raw-logit consistency, validation calibration, deletion first; (3) narrow the causal thesis, do the matched-content check; (4) gates on paired win rates, fault-wise uncertainty, non-collapse, beat-conditioned selection; (5) keep the v1 primary and blend freeze, specify v2's exploratory evidence, keep Module 3 measures independent.

**Executor verification**: rho .221 [.116, .324], picks 5.48 vs 4.91, 2 seams with no passing modern take and 4 with one: reproduced.

<details>
<summary>Raw response</summary>

**Q1. The diagnosis identifies a real weakness, but overstates its cause.**

D1 supports a narrow conclusion: v1 performs poorly on the supplied between-recording chroma-compatibility test. The stored results confirm .53 for v1, .54 without its beat rule, .72 for MERT cosine and .80 for chroma. These are **within-anchor paired win rates**, not ROC AUCs; see [compare_measures.py](<research/2026-12-12/scorer-v2/packet/code/compare_measures.py:119>).

D3’s association is also reproducible. From the supplied per-take artifacts, I obtain mean within-seam LTAS Spearman **.221**, with a 95% song-cluster bootstrap interval **[.116, .323]**. All 384 stored scores obey the stated ensemble/beat-penalty arithmetic, and all 32 frozen scorer picks maximize their stored final score. There is no evident score-arithmetic or pick-lookup error.

However, the final-pick comparison partly attributes the beat rule’s behavior to the network. With tie-aware ranks:

- Actual picks average **5.48/8** in LTAS similarity to B.
- Random selection among beat-passing candidates, using all eight when none pass, averages **4.91**, rather than 4.5.
- The excess is **.58**, with song-cluster bootstrap interval approximately **[−.07, 1.17]**.

Thus the network association is convincing; additional preference attributable to its ranking *after beat eligibility* is less decisive. These intervals use 50,000 song-cluster resamples, preserving both seams.

D2 demonstrates reduced sensitivity to one simulated ageing chain in the **pre-key/tempo models**. It does not establish that final v1 is production-invariant, or exclude production effects outside that chain. D4 remains confounded by groove, arrangement and musical suitability; its seam-level Wilcoxon ignores song clustering. D5 shows that identity similarity is available to the architecture, not that it is the sole remaining discriminative cue. Approximate chroma/tempo matching does not control phrase position, chord progression or rhythmic compatibility.

The production-RRI extractor, raw distances and denominator handling are absent. Consequently, I verified associations with the stored values, not their upstream computation. Assuming the stated formula with a positive shared denominator, denominator size alone cannot manufacture within-seam Spearman correlation: RRI is a monotonic transformation of distance. It can distort absolute magnitudes and the multi-feature average.

**The single cleanest check:** a matched-content counterfactual, crossing a controlled musical fault with a production change toward/away from B. Keep notes, timing, phrase position and RMS fixed for the production contrast, and balance processing across conditions. Test whether v1 rewards B-like production while musical content is unchanged. This isolates production preference from “these takes simply join better.” It would not, by itself, prove singer/instrument identity bias; retain that distinction.

---

**Q2. The proposed direction is plausible, but neither F2 nor pairwise loss is yet justified as necessary or sufficient.**

Run the deletion model first and choose between recipes on validation controls. The claim that deleting identity negatives necessarily leaves cross-recording harmony unlearned is unsupported: a pretrained representation plus same-recording fault supervision might generalize adequately. If deletion suffices, prefer it.

The central limitation is:

`score(seam) = musical_fit(seam) + recording_pair_offset(A, B)`

The offset cancels inside every proposed pairwise comparison. Different deployment takes can nevertheless have different offsets. Therefore, pairwise supervision **removes direct reward for identity discrimination; it does not guarantee identity-invariant ranking across takes**.

F2 needs these concrete revisions:

- **Establish the direction of each fault.** Existing partner selection permits a nearest-tempo fallback beyond 6%; genre matching is optional. A nominal tempo fault can repair an existing mismatch. Match the control tempo explicitly and reject perturbations that improve the targeted relationship. Pitch contrasts also require credible local compatibility and should remain described as weak labels.
- **Use the actual seam context.** Partner selection compares the anchor’s following four seconds, not its left-hand seam context. Shared fractional beat phase does not align downbeats or bars. Do not present these controls as phrase-correct joins. These behaviors are visible in [cross_era_training.py](<research/2026-12-12/scorer-v2/packet/code/cross_era_training.py:270>).
- **Specify processing, gain and ageing together.** Equal stretcher magnitudes do not eliminate content-dependent artifacts. `moved()` restores level from rate-dependent local windows, whereas partner construction matches the natural right side’s RMS. Define one consistent gain policy, matched ageing parameters and residual-level checks; see [key_tempo_seams.py](<research/2026-12-12/scorer-v2/packet/code/key_tempo_seams.py:39>).
- **Replace the inherited sigmoid-view penalty.** A common logit shift leaves pairwise loss unchanged but can saturate sigmoid and artificially reduce its view variance. Use an explicitly weighted raw-logit consistency penalty, with appropriate regularization, rather than retaining this loophole.
- **Implement explicit pair mappings and weights.** Map `natural→a_*/d_*`, `natural_moved→f_*`, and `partner_moved→partner_*`. Existing weighting balances positives and negatives by input folder, not every fault kind equally. Existing `families()` computes pooled AUC across anchors, so it cannot implement the proposed matched-pair checkpoint criterion unchanged; see [generator_faults.py](<research/2026-12-12/scorer-v2/packet/code/generator_faults.py:225>).

Comparing v2-del with v2 changes both data and loss. That is sufficient to evaluate a **combined supervision recipe**, but cannot show that pairwise loss specifically is necessary. Add only one intermediate control—F1+F2 with balanced BCE—if making that stronger claim.

---

**Q3. The gates are useful engineering targets, but their statistical interpretation needs substantial repair.**

**Claim 1**

The actual counts are harmony **241**, shifted faults **247**, other principal contrasts **256**, but fade/level/skip only **85/86/85**. These counts are recorded in [real.json](<research/2026-12-12/scorer-v2/packet/data/real.json>).

Keep .65 harmony, a .10 point improvement and .80 F2 performance as provisional advancement targets, with these qualifications:

- Use **matched-pair win rates with half credit for ties**, both for validation selection and the corresponding test claim. Preserve unrounded per-anchor predictions; current rounded aggregates cannot supply paired confidence intervals.
- Require a paired interval supporting improvement over v1. A point improvement of .10 plus an interval excluding zero does not establish that the population improvement is at least .10.
- Report every retained fault family. An average within .03 can conceal a serious level, gap or phase regression. If claiming noninferiority, use a one-sided paired interval against the declared margin; small subsets may yield an inconclusive result.
- Keep raw-network and beat-gated results separate. Otherwise the unchanged tracker can conceal a weak learned model.
- Preserve dependence between faults/views and account for reused partner recordings. Anchor-only resampling does not capture every shared-source dependency.

The harmony test uses chroma-derived partner selection and same-era partners. It is an informative compatibility diagnostic, but neither independent perceptual harmony ground truth nor direct proof of cross-era deployment quality. Passing .65 also remains below the existing .72 MERT and .80 chroma references. Explain the intended gain as a useful **combination of compatibility and fault sensitivity**, not harmony superiority.

The split description also needs correction: the report explicitly says artist identities are metadata names and aliases/recording families are not certified. Claim known-group separation, not certified artist disjointness.

**Claim 2**

“Mean rho ≤ .05 and its CI includes zero” does **not** establish neutrality. An imprecise, substantially positive effect can satisfy that rule.

The defensible primary claim is **reduced LTAS association**, requiring a paired song-cluster interval for v2−v1 below zero. To claim negligible positive preference, additionally require an upper confidence bound below a justified, predeclared tolerance. Sixteen songs may not support a tolerance as tight as .05; report inconclusiveness rather than relaxing it after seeing results.

Also:

- Evaluate actual picks against the beat-eligible random baseline, alongside network correlation.
- Treat constant-score seams as a discrimination failure or undefined correlation, not automatic neutrality.
- Keep own-versus-modern descriptive. Make LTAS the main production diagnostic; the mixed RRI average adds denominator sensitivity and a width component the mono scorer cannot directly observe.
- Remove the real-batch-triggered feature-removal fallback. Selecting a variant using these same RRI results compromises their status as independent evaluation.

The generated-fault artifact contains only **three songs, six seam summaries**. Its .03 tolerance is a regression-fixture criterion, not population noninferiority evidence. The builder `known_faults.py` is absent. Moreover, “other song” is not inherently a bad cross-recording join; making its rejection mandatory risks reinstating the original shortcut. Retain it as descriptive unless an independent musical fault is established.

What is unnecessary: additional model families, a broad benchmark expansion, or testing every possible ablation. What is essential: valid contrasts, correct paired statistics, a non-collapse check and evidence about the actual selection policy.

---

**Q4. Option A is sounder for this report.**

Preserve v1 as the registered primary and preserve the frozen blend arm. Register v2’s exploratory role before formal responses and disclose the previously viewed pick-sheet summary.

There is an important limitation: existing v1-versus-random questions can assess v2’s predictions on the **presented pairs**, but cannot estimate the benefit of v2’s best-of-eight picks when those picks were never presented. That stronger exploratory claim requires actual v2-pick questions, separately specified and frozen.

Option B is defensible only if:

- The owner explicitly authorizes the change under [CONTEXT.md](<research/2026-12-12/scorer-v2/packet/CONTEXT.md>).
- A dated amendment records the new primary, prior exposure, selection criteria and revised analysis.
- The required known-answer checks use synthetic fault controls, without consulting human answers.
- All affected picks, controls and pages are frozen before formal responses.

Passing the present gates alone is insufficient because their interpretation is defective.

For blend, explicitly retain **blend-v1**, or rebuild and label **blend-v2** under the amendment. Do not silently change it. The stored blend picks are consistent with *up to four beat-passing candidates, then surprise, with scorer fallback when none pass*; the brief “top four” description is incomplete, and the selection source is absent.

---

**Q5. Keep seam scoring separate from leakage and copying objectives, but qualify “independent judges.”**

Do not add a production-RRI or copying term merely to make Module 1 agree with Module 3. A seam scorer should assess continuity; the overall selection policy can separately express production and copying requirements.

Three conflicts remain:

1. F2 and pairwise training do not ensure era neutrality. Musical compatibility and era-related instrumentation or groove can remain correlated.
2. Harmony similarity can reward copying. **Harmony RRI near 1 is not a copy detector**: matching key or note distribution does not establish copied audio, and some copying can evade those summaries.
3. A combined reranker using Module 3’s measures cannot then claim independent validation from those same measures.

“v2 never reads them” must cover development and selection, not just inference. A real-batch LTAS gate that chooses the model or triggers feature removal uses that metric for selection.

Retain Module 3’s measures as separate outcomes for a frozen seam-only scorer. For a combined policy, report selected-on measures as such and use independent evidence for the corresponding claims. The existing join-only listening instruction validates neither modern-production retention nor non-copying. Module 3’s summarized experiments have no underlying artifacts here, so they cannot resolve these questions in this review.

---

**Q6. Yes—v2 could become worse while passing several proposed checks.**

The main risks are:

- **Flat or arbitrary real-take rankings:** synthetic fault discrimination need not transfer to ordering unmodified candidates; low production correlation can reflect lost sensitivity.
- **Loss of useful continuity cues:** some singer, instrumentation and arrangement differences coincide with genuine structural discontinuities.
- **Incorrect F2 supervision:** perturbations can repair mismatches, while controls may already have unsuitable bar or phrase positions.
- **Copy preference:** removing identity-negative supervision supplies no anti-copy protection.
- **Beat-rule dominance:** two seams have no passing modern candidate; four have exactly one. Under the intended eligibility ordering, head retraining cannot change the four singleton choices. Define the all-fail fallback explicitly.
- **Calibration and preprocessing effects:** ensemble normalization currently uses synthetic-test logits, whose standard deviations affect ensemble weights. Calibrate v2 on a fixed training/validation reference. Also reconcile the four-second-per-side synthetic beat evaluation with eight seconds per side in deployment; see [score_seams.py](<research/2026-12-12/scorer-v2/packet/code/score_seams.py:45>).
- **Untrained feature masking:** removing level/centroid inputs at inference changes the input distribution and may erase desired fault sensitivity. Delete this fallback.

**Scores**

| Dimension | Score |
|---|---:|
| Problem Fidelity | 8/10 |
| Method Specificity | 6/10 |
| Contribution Quality | 6/10 |
| Frontier Leverage | 8/10 |
| Feasibility | 8/10 |
| Validation Focus | 5/10 |
| Venue Readiness | 5/10 |

For dimensions below 7:

- **Method Specificity — CRITICAL.** F2’s ordering, gain policy, pair mappings and retained regularizer are underspecified or unsafe. **Fix:** qualify controls, reject corrective perturbations, implement explicit pair mappings/macro weighting, replace sigmoid consistency and use matched-pair validation.
- **Contribution Quality — IMPORTANT.** The proposal treats removal of an incentive as removal of a causal mechanism, and attributes a bundled change to pairwise loss. **Fix:** frame one supervision-repair contribution; prefer deletion if sufficient, or add one BCE control only if claiming loss-specific necessity.
- **Validation Focus — CRITICAL.** The plan confuses metrics, overstates sample sizes, mistakes non-significance for neutrality and incompletely evaluates final selection. **Fix:** use paired predictions and intervals, fault-wise retention, a justified neutrality bound or weaker claim, and beat-conditioned pick comparisons.
- **Venue Readiness — IMPORTANT.** The packet establishes a useful application failure but not strong mechanism identification, distinctive novelty or perceptual benefit from corrected ranking. **Fix:** demonstrate the matched-content causal distinction and actual cross-candidate benefit, then make a narrowly supported contribution claim. A larger model is not the missing ingredient.

**Overall score: 6.70/10**, using the requested weights.

**Simplification Opportunities**

1. Make deletion with BCE the first candidate; retain it if validation supports adequacy.
2. Treat F2 and pairwise training as one recipe unless a specific loss claim warrants the single additional control.
3. Delete adaptive test-time feature removal and the optional “evaluation protocol” contribution; keep evaluation in service of the method.

**Modernization Opportunities: NONE.** Frozen MERT is an appropriate foundation-model primitive. Nothing in this packet justifies adding an LLM, diffusion model, RL component or larger encoder.

**Drift Warning: NONE.** The proposed intervention still targets cross-era seam ranking. Its claims currently exceed what the supervision and evaluation establish.

**Verdict: REVISE.** Correct F2’s relative labels, the pairwise-training interface and the validation gates before implementation. Retain the focused scorer intervention and default to Option A.

**Ranked action items**

1. Fix F2’s fault direction, actual-boundary matching and gain/ageing policy.
2. Implement explicit matched pairs, raw-score view consistency and validation-based calibration; try deletion first.
3. Narrow the causal thesis and perform the single matched-content check if retaining a causal production-bias claim.
4. Rewrite the gates around paired win rates, fault-wise uncertainty, non-collapse and beat-conditioned selection; treat real-batch neutrality as unproved unless its bound is met.
5. Preserve the v1 primary and blend freeze; specify exactly what exploratory listening evidence v2 will receive and keep Module 3 selection criteria distinct from independent evaluation.
</details>
