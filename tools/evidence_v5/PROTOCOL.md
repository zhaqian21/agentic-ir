# V5 fixed-action protocol

Lock the implementation, synthetic tests and this protocol before scoring. The earlier
100 paired questions are a reused development cohort. Prior work identified long
malformed repeats and missing passages. No question ids, answers, domain-specific
lexicons, document priors, future turns, or hop counts are features. Do not adjust
the policy on these outcomes. Keep the separate 180-question pool sealed.

## Design

Use the pinned SIEVE BM25 text loop at 4794575 with the controller from #3 (b57242a),
V3/V4 from #6 (134fdc2) and search argument repair from #7 (377c998). Retain raw
steps, rank order, original V4 controls, same 100-step cap and the original context
budget. Use the SIEVE listing snippet as the unit of length (32 o200k tokens).

* For an eligible single long fetch, use the document opening and literal,
  source-ordered passages. Prefer new question concepts by within-document inverse
  frequency, then heading, phrase and active-query matches. Keep nearby context
  within 16 snippets. Require coverage of every observed non-title question and
  query concept. Pass small reads, infoboxes, truncated and ambiguous responses through.
  That coverage rule cannot protect unknown answer spans.
* An anchored search card with missing question concepts can trigger **one** local
  body fetch per episode. Exact title in the current query or a repeated title
  in the question is required. Ignore soft fallbacks and previously opened pages.
  Choose a single visible id before accessing its text. Charge the actual local
  fetch even if no passage qualifies. Append at most four snippets of literal
  text including source and heading if a missing concept occurs. This can reach
  content outside the short listing. No other corpus inspection or extra model call.
* From one snippet width up, skip a search dispatch only for an identical query
  and k with a known parser/type rejection or the same still-active ranking.
  Preserve the first raw proposal. Condense redundant parser diagnostics and use a
  backward reference for byte-identical repeat calls and observations in the retained
  context. Never guess that two different queries mean the same thing.
* On a shifted history window defer to V4. Auxiliary reads do not modify primary
  search state. Expose them in the audit and include them in work counts.

## Fixed evaluation

Use the exact prior 100-question order. For two paths affected by malformed first
calls use only the recorded successful steps from the repair continuations.
Exclude any budget-only forced answer. Do not drop or replace either question.
Use the original model proposals before redirects and repairs. Run repaired V4
and V5 on identical recorded inputs, plus each of the three components separately.
Use the real local fetch implementation for auxiliary reads. Verify dispatch,
raw step identity and rank state. Test the real Lucene wrapper independently of
the historical recording. Keep six separate development paths for a secondary
transfer check only.

Count sum of message-content tokens at each recorded model request, including
system and question. Report fixed-path input sizes, changed prompts, logical
searches and reads, skipped dispatches and actual local probes. Report the
unrequested next input after incomplete paths separately. Do not infer real
uncached usage, future model decisions, latency savings or V5 answer accuracy.
Distinguish fully unchanged source prompts from fixed actions after divergence.

For each question evaluate source-attributed passages shown by the last recorded
request. Score gold answer token spans in titles, snippets or read text separately
from spans on a labeled support document. Exclude query echoes, ids, control text
and tool calls. Do not join across gaps or sources. Record the first exposure,
passage gains/losses and coverage of support documents opened with text shown.
Report paired wins/losses/ties, hop strata and sensitivity to the largest saving
and the two partial paths. Rank recall is invariant to display edits. More read
coverage or a matching literal is not proof of correct reasoning. Retain adverse
outcomes. Future accuracy claims need new end-to-end paired generations.
