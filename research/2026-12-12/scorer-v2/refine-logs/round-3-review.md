# Round 3 Review: REVIEW_UNAVAILABLE

**Requested**: Codex, resumed session 01a2672b-ec6f-7552-94d3-7e1b42043250, pinned to gpt-6-astra at ultra, read-only, on
`packet/codex_round_3_review_bundle.md` (which asks for a fresh judgement of `round-2-refinement.md`).

**What happened** (`raw/round-3.log`, 2026-12-12 06:31:12-06:32:20): the session started on gpt-6-astra / ultra / read-only,
read the bundle and several code files, then stopped with
`ERROR: You hit your spend cap set by the owner of your workspace. Ask an owner to increase your spend cap to continue.`
The response file `raw/round-3-review.response.md` is empty. No score, verdict or finding was produced.

**Handling** (ARIS reviewer-backends: an unavailable selected backend is REVIEW_UNAVAILABLE; do not silently switch providers):
- No retry (the cap is set by the workspace owner and would fail again) and no substitute reviewer.
- The last completed review stays the verdict on record: **round 2, 7.85 / 10, REVISE** (gpt-6.2-astra / high).
- `round-2-refinement.md` applies all four of round 2's ranked actions, but no reviewer has scored it.
- Per research-refine-pipeline, planning continues under REVISE because round 2's remaining weaknesses are documented and are
  either specifications already written into the plan or outcomes the planned experiments measure (REVIEW_SUMMARY.md).
- If the owner raises the cap, round 3 can be run on the same bundle without changes.
