# 修改報告（Refinement Report）

- **問題：** Module 1 的接點評分器 v1 偏好聽起來像 B 的版本（Module 3 算成年代外洩），而且在兩個不同錄音之間不看和聲。
- **最初的要求：** 「想一下我跟module 3衝突的地方 改一下我的評分方式做出最適合我們題目的評分器」，用 ARIS。
- **日期：** 2026-12-12
- **輪數：** 3 / 5（第 3 輪 REVIEW_UNAVAILABLE）
- **最後分數：** 7.85 / 10（第 2 輪）
- **最後結論：** REVISE

## Problem Anchor

原文見 `REVIEW_SUMMARY.md`，三輪沒有改過。

## 檔案

- 審查摘要：`refine-logs/REVIEW_SUMMARY.md`
- 最後提案：`refine-logs/FINAL_PROPOSAL.md`（中文）。英文原文：`refine-logs/round-2-refinement.md`
- 每輪紀錄：`round-0-initial-proposal.md`、`round-N-review.md`、`round-N-refinement.md`、`score-history.md`
- 給 Codex 的唯讀資料夾：`packet/`（程式複本、自動分數、Module 2/3 摘要；沒有音檔，沒有任何人的作答）
- 追蹤紀錄：`module1-gpu/.aris/traces/research-refine/2026-12-12_run01/`

## 分數變化

| 輪 | Problem Fidelity | Method Specificity | Contribution Quality | Frontier Leverage | Feasibility | Validation Focus | Venue Readiness | 總分 | 結論 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | 6 | 6 | 8 | 8 | 5 | 5 | 6.70 | REVISE |
| 2 | 9 | 8 | 7 | 9 | 8 | 6 | 6 | 7.85 | REVISE |
| 3 | - | - | - | - | - | - | - | - | REVIEW_UNAVAILABLE |

審查模型：
- 第 1 輪：gpt-6-astra，ultra。
- 第 2 輪：gpt-6.2-astra，high。resume 沒有沿用第 1 輪的設定。
- 第 3 輪：指定 gpt-6-astra，ultra，但在花費上限停下，沒有結果。

## 每輪紀錄

| 輪 | 審查者的主要意見 | 改了什麼 | 結果 |
|---|---|---|---|
| 1 | 先試刪除模型；F2 的錯誤方向、增益、老化要定清楚；改用成對勝率和配對區間；中性要等價區間；聽測用 Option A | 刪除模型為主，F2 為備案；加入只改 EQ 的反事實；統計改寫；聽測 Option A | 部分解決 |
| 2 | V2 必過；樣本少的規則；只在 V1 失敗時升級；共同校準；只算驗證集；EQ 算圖規格；分母；用詞 | 全部照做（見 `round-2-refinement.md` 的 Changes Made） | 已修改，未經複審 |
| 3 | 沒有結果（花費上限） | 無 | 無法判斷 |

## 最後提案重點

- v2 ＝ v1 的訓練配方原封不動，只把 b_same_era、c_cross_era 從 train 和 valid 拿掉。
- 只用合成資料的驗證集決定要不要採用。V1（別首錄音之間的錯誤）、V2（保留原有錯誤偵測）、V3（對 EQ 中性）三項都要過。
- 鎖定後只評估一次。合成 test 看和聲、錯誤偵測、EQ 敏感度；真實批次看和 LTAS 的關聯，以及往 B 調 EQ 的反事實。
- 聽測照舊：v1 是主要評分器，v2 只登記成探索性分析。
- 沒有任何一個條件過關時，v1 照常使用，v2 當作探索性結果報告。

## 方法演變的重點

1. **最重要的簡化：** 從「成對 loss 加上別首錄音的錯誤樣本」改成「只刪兩種資料列」。介入只有一個，結果可以直接歸因。
2. **最重要的機制補強：** 加入內容不變、只改 EQ 的反事實（合成和真實批次都做）。這樣「偏好像 B」可以直接量，不只看相關。
3. **維持簡單的理由：** 凍結的 MERT 已經足夠，三輪審查都認為不需要新的大模型。

## 反駁與偏題紀錄

| 輪 | 審查者說 | 我的回應 | 結果 |
|---|---|---|---|
| 1 | 若要主張成對 loss 本身有用，需加一組「F1+F2 配 BCE」的中間對照 | 不主張 loss 本身有用，所以不加這組 | 審查者的條件本來就是「若要主張」，所以不構成衝突 |
| 2 | 可拿掉真實批次反事實的音高因子 | 接受，拿掉 | 已拿掉 |

## 剩下的弱點

1. `round-2-refinement.md` 的修改沒有經過複審。
2. 核心假設還沒驗證：同錄音內學到的錯誤偵測，能不能用在不同錄音之間（V1、C1a、C1b）。
3. C2b 只測音色平衡。樂器、歌手、律動造成的相似沒有測到。
4. 合成的別首錄音對照只對齊拍子相位，不主張小節或樂句對齊。
5. 驗證集每種 d_* 只有 42–43 組，V2 的門檻容易被一兩次翻轉觸發。

## 下一步

- 結論是 REVISE，但剩下的弱點都已記錄，而且會由計畫中的實驗量出來。所以依 research-refine-pipeline 繼續做實驗計畫：`EXPERIMENT_PLAN.md`。
- 如果之後提高 Codex 的花費上限，可以用同一份 `packet/codex_round_3_review_bundle.md` 補跑第 3 輪。

## 審查者原始回覆

<details>
<summary>第 1 輪（gpt-6-astra，ultra）</summary>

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

<details>
<summary>第 2 輪（gpt-6.2-astra，high）</summary>

**Verdict: REVISE. Weighted score: 7.85/10, up from 6.70.** The original Problem Anchor is preserved. The scorer still ranks eight generated takes by how well each joins the same old chorus. Keeping v1 as the registered listening primary and evaluating v2 on the presented pairs is sound. The packet contains a revised protocol and the original v1 artifacts. Deletion-model performance, F2 performance and counterfactual effects remain unmeasured.

The dominant contribution is sharper. Removing the two negative training rows asks a precise question: **how much does teaching a scorer to reject other recordings hurt its ability to rank joins between recordings?** Frozen MERT is appropriate for that question. The conditional F2 recipe is sufficiently concrete to implement. The remaining issues concern which model the rule can adopt and what the experiments would establish.

| Dimension | Score | Assessment |
|---|---:|---|
| Problem Fidelity | 9/10 | The deployment task, candidate set and listening primary remain intact. |
| Method Specificity | 8/10 | The row filter, pair mappings, gain policy, loss and fallback are explicit. Calibration and counterfactual rendering need tighter specifications. |
| Contribution Quality | 7/10 | The deletion experiment is focused. Attribution depends on comparing models under common calibration and reporting which recipe produced the result. |
| Frontier Leverage | 9/10 | The frozen music encoder makes a targeted supervision experiment feasible. |
| Feasibility | 8/10 | Existing head timings support the training budget. The revised rendering pipeline and its timing have yet to be verified. |
| Validation Focus | 6/10 | **CRITICAL.** The adoption rule can advance a failed model, and two gates measure different things from the claims attached to them. Make fault retention mandatory and tie each claim to its own comparison. |
| Venue Readiness | 6/10 | **IMPORTANT.** A row deletion plus improvement on constructed faults would make a useful course result. A stronger paper needs evidence that removing those rows changes ranking **across different candidates** under matched calibration. |

**V1–V3 are reasonable validation screens once the adoption rule is repaired.**

- **V1, between-recording faults.** A .70 floor per fault and .80 macro target are reasonable engineering choices. Their precision depends on the number of pairs surviving the tempo and chroma filters. Report attempted and retained counts by kind and predeclare what happens when support is too small. The key filter makes the estimand particularly specific: performance on shifts already verified to worsen four-second chroma similarity. The scorer itself receives a chroma feature. V1 can therefore pass while the model still ranks two unmodified candidate recordings poorly. Keep the unprocessed, different-partner harmony comparison as the transfer check. If only that test improves, claim improved chroma-compatibility ranking. Claim improved cross-recording *fault detection* only if the corresponding held-out fault results support it. [Control construction and claim criteria](<research/2026-12-12/scorer-v2/packet/round-1-refinement.md:145>)
- **V2, fault retention.** The macro floor and per-kind floor serve distinct purposes and are worth keeping. With 128 validation anchors and roughly 42–43 examples per rotating `d_*` kind, two net lost wins are about .047 and three are about .070. A single additional reversal can trigger escalation. Publish the paired losses and gains alongside the decision. The proposed one-sided test intervals are appropriate for the later noninferiority claim, including an inconclusive result when precision is insufficient.
- **V3, production preference.** The absolute band of .40–.60 is usable as a tolerance for *how often* the model favors one EQ direction. At 128 independent, untied pairs, the standard error around .50 is already .044, before partner reuse or exclusions. The alternative “.10 closer than v1” permits a model to pass at .80 if v1 is at .90. That establishes improvement while leaving a substantial preference. Also, a consistent but negligible score change can win nearly every pair. Use the absolute band if adequacy is required, and report improvement against v1 separately. Report the paired score displacement relative to ordinary within-seam score spread so readers can judge whether the effect could change a pick.
- **Adoption.** Delete “adopt the one passing more.” A model can win that count after a serious loss on gaps or level jumps. If deletion passes the required criteria, freeze it. Escalate for the failure F2 directly addresses: poor transfer to between-recording faults. F2 has no toward/away EQ pairs in its loss, so a V3-only failure provides little rationale for building it. If neither candidate meets the mandatory criteria, retain v1 for operational use and report the v2 result as exploratory. This leaves the experiment informative even when its hypothesis fails. [Validation decision rule](<research/2026-12-12/scorer-v2/packet/round-1-refinement.md:159>)

**The EQ counterfactual is balanced in cell count, but mirror-image dB curves do not balance every acoustic cue.** The \(32 \times 8 \times 2 \times 2 = 1{,}024\) renders give a valid within-take comparison of EQ direction at each pitch condition. Half the level-independent spectral difference, symmetrically clipped, is a sensible intervention. The resulting effect concerns sensitivity to **this EQ change**. Its interpretation depends on three details.

1. **Match the final render locally.** Compute one level-independent target curve per take and use its exact signed mirror. Specify the EQ/pitch order, padding and trim. Apply the same crossfade and a common linear output gain, with enough headroom to avoid differential clipping or limiting. Four-second RMS restoration can leave different loudness jumps in the few hundred milliseconds nearest the seam, where v1 measures them. A signed mean within 0.5 dB also allows opposite errors to cancel. Check per-pair absolute local level differences, peak/crest changes and the achieved LTAS change on the rendered A side for both entry and exit. Report failures by pitch condition. A residual crest change limits any attribution to tone balance alone. [Scorer level windows](<research/2026-12-12/scorer-v2/packet/code/cross_era_training.py:299>)
2. **Make EQ direction the primary matched contrast.** Using the same stretcher does not ensure equal artifacts at zero and one semitone. A semitone move can also improve an originally mismatched take. “Unshifted” and “shifted” are accurate labels. If retaining the pitch factor, create one shifted waveform per take and reuse it across both EQ directions, counterbalance the shift sign, and report whether the EQ effect changes with pitch. A positive unshifted-minus-shifted score alone cannot establish musical-fault sensitivity. The held-out directed F2 controls already test that claim. [Stretcher implementation](<research/2026-12-12/scorer-v2/packet/code/key_tempo_seams.py:39>)
3. **Preserve the pairing in inference.** Compute the EQ difference within take and pitch, then summarize within seam and song. Resample the 16 songs with all their conditions together. Name the ungated network score as the primary outcome so that an EQ-induced beat-tracker flip cannot dominate the measured production effect. Use paired win rates for a comparison unaffected by logit scale, alongside score displacement for magnitude. The 1,024 renders provide 16 song clusters.

**Three corrections materially affect attribution and reporting.**

- **Calibration changes the ensemble.** v1 uses a test-set SD for each head-seed and v2 proposes a validation-set SD. Those divisors change relative head weights and can change picks. Keep frozen v1 for the operational comparison. For the deletion mechanism, also score its existing checkpoints using the **same fixed validation row IDs, views and weights** used to calibrate the deletion model. This costs no retraining. If escalation is selected, retain deletion’s results and attribute the selected model’s performance to the bundled recipe. The existing trainer also evaluates the test split after selecting each checkpoint. Implement a validation-only training path, and filter by original row indices so deletion preserves the mapping from rows to cached joint frames. [Ensemble calibration](<research/2026-12-12/scorer-v2/packet/code/score_seams.py:54>) · [Training and test evaluation](<research/2026-12-12/scorer-v2/packet/code/generator_faults.py:241>)
- **Correct the pick denominator.** Four seams have exactly one passing take and a forced pick. Two have zero passers and revert to network order over all eight, so **28 seams can change**. Recalculation gives tie-aware v1 pick rank versus eligible-random rank of **5.48 vs 4.91 across all 32**, **5.64 vs 4.98 across the 28 changeable seams**, and **5.58 vs 5.02 across the 26 with at least two passers**. Use all 32 for the deployed policy and label any subset explicitly. [Scores](<research/2026-12-12/scorer-v2/packet/data/scores.json>) · [Frozen picks](<research/2026-12-12/scorer-v2/packet/data/picks.json>) · [Production RRI](<research/2026-12-12/scorer-v2/packet/data/production_rri.json>)
- **Match the wording to the statistical bound.** An upper 95% bound below +.10 supports “no meaningful **positive** LTAS association.” A strong preference *away* from B also passes. For neutrality in both directions, require the interval to lie inside a predeclared equivalence band. Keep the paired reduction in rho as the primary claim. Define how constant-score seams enter the decision, since silently dropping their undefined correlations can make a collapsed scorer look better. The observed v1 results motivated this revision, so describe the freeze as prospective for **v2 outputs**. [Real-batch claim criteria](<research/2026-12-12/scorer-v2/packet/round-1-refinement.md:201>)

**Drift warning — NONE.** Option A preserves the listening study. Exploratory agreement on presented pairs answers a legitimate question. If the owner adds v2-pick questions only where the pick changed, their direct estimate applies to those changed seams.

**Simplification opportunities.** Drop the fallback that counts passed gates. Keep the real-batch matched EQ comparison and drop the pitch factor if the deadline is tight. That halves the counterfactual rendering load and retains the direct test of production preference. The descriptive RRI composite and optional listening extension are lower priority than per-pair render checks.

**Modernization opportunities — NONE.** The open question concerns supervision and evaluation. The existing frozen encoder supports the proposed test.

**Ranked remaining actions**

1. Make retention mandatory, define insufficient-support outcomes, and specify when a failure warrants F2.
2. Freeze a common calibration reference and isolate validation-only training before computing v2 test outputs.
3. Specify the paired EQ render, local level/crest checks and song-cluster analysis before rendering.
4. Correct the pick denominators and limit each conclusion to the measured outcome: reduced LTAS association, sensitivity to a controlled EQ change, or improved ranking on the specified musical controls.
</details>

<details>
<summary>第 3 輪（指定 gpt-6-astra，ultra）：沒有回覆</summary>

```
ERROR: You hit your spend cap set by the owner of your workspace. Ask an owner to increase your spend cap to continue.
```

</details>
