# Round 3b Review: REVIEW_UNAVAILABLE

**Requested** (the owner asked for this re-run once the Codex spend cap reset at 11:15): Codex, resumed session
01a2672b-ec6f-7552-94d3-7e1b42043250, pinned to gpt-6-astra at ultra, read-only, on `packet/codex_round_3b_review_bundle.md`.
The bundle asks for four parts: A, a fresh score of `round-2-refinement.md`; B, an audit of the implementation; C, the results
against the claims; D, the next step.

**What happened** (`raw/round-3b.log`, 2026-12-12 11:16:12-11:18:59):
- The session started on gpt-6-astra / ultra / read-only (log header).
- It read the bundle, `RUN_NOTES.md`, `results/evaluation.json`, `results/posthoc.json`, `results/freeze.json`,
  `results/batch_scores.json`, `results/render_checks.json`, `data/production_rri.json` and most of `code/identity_blind.py`.
- It wrote one interim line: "The saved decision rejects v2 on all three validation criteria. I'm checking whether the
  implementation supports that decision and whether the reported reductions in production preference survive the bootstrap
  corrections and level-confound analysis."
- It then stopped with `ERROR: You hit your spend cap set by the owner of your workspace. Ask an owner to increase your spend cap
  to continue.`
- `raw/round-3b-review.response.md` is empty. No score, verdict or finding was produced.
- Thread tokens went from 256,836 to 325,489, so this turn used about 68.7k.

**Handling** (as in round 3; ARIS reviewer-backends: an unavailable selected backend is REVIEW_UNAVAILABLE, and the executor
does not silently switch providers):
- No retry, since the cap is reached and a retry would fail. No substitute reviewer.
- The verdict on record stays **round 2, 7.85 / 10, REVISE**.
- The implementation and the results have had only the executor's own checks (`packet/RUN_NOTES.md` items 9-13):
  - an independent recomputation of C2a, C2b, the picks and own-vs-modern from the stored scores (all equal);
  - a hand recomputation of V1-V3;
  - the post-hoc partner-cluster and level-clamped analyses;
  - a reproduction of v1's training with the new code: joint_mlp exact; the attention heads differ within their run-to-run
    variation.

**For a next attempt.** Each resumed step re-sends the thread's history (about 257k tokens), and this turn also read two large
JSON files. A next attempt needs a raised cap or the next reset. It would cost far less in a fresh thread (`codex exec`, not
resume) with the same model, effort and read-only sandbox, since the bundle already carries the history. That choice is the
owner's; nothing was started.
