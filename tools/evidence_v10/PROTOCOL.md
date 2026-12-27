# V10 offline protocol

This is a development replay of the known V9 cohort. The failure categories and
aggregate V8/V9 results motivated development. No new holdout claim is made.
Freeze the policy, test fixtures and analysis choices in a separate commit before
evaluating V10. Fix implementation failures transparently. Do not tune on the replay.

## Cohorts and comparators

Use the original 30 plus 70 first attempts in their original order, 34/33/33
two/three/four-hop items. The ordered private manifest has SHA-256
`0faa300e482f2ac7cc62ea71c840c3dff1fa3cdecf5673bc9711935e693f585f`.
The two missing answers count as failures. Secondary views cover the 83 with
no reserved-subquestion overlap, the extension alone, the three hop strata,
the common nonempty drafts and the same 100 with the two existing repairs
substituted. No resampling or new generation.

Reference [V9 study](https://github.com/zhaqian21/agentic-ir/pull/13)
at `5ce6cd5`. Use LongCat-2.6-Flash-Preview receipts on the same fixed SIEVE
BM25 index and corrected search arguments. Draft, V8 and V9 paths are historical.
Every fixed-draft arm uses the identical original draft per item. Review costs
are incremental, the cost of an arm includes one copy of the draft. No summation
of the shared draft across arms as actual spend.

## Two V10 questions

1. What can change **after** the fixed draft with no new generation?
   Run `review.run` with direct coverage enabled and `confirm=None`. Only the
   V9 blind first request may be replayed, after model, full messages, output
   limit and stop sequence match. Preserve the draft if an independent judgment
   is needed. A queued judgment is not a correction. Execute at most one local
   top-five search plus one body read in a fresh SIEVE state per gap. No V8
   candidate, V9 second answer or benchmark annotations enter the policy.
2. What would change **during** generation with early exit and fresh adjudication
   enabled? Use `stream.Chain` after each nonterminal tool observation, before
   reading the next model request. On the first intervention discard the unseen
   suffix including post-draft review. A compressed finish replaces it. Otherwise
   allow the fixed-draft decision or its one fresh relation check. Do not splice
   future observations into new prompts. A required fresh response is unknown.
   For each unknown count zero and one in separate EM bounds. An empty packet
   without evidence is an abstention. Never infer correctness from the old suffix.

## Settings fixed independently of item identity

- Preserve the V9 blind request (6,400 serialized evidence bytes, 768 output
  tokens). Allow 2,560 more evidence bytes for review. A citation must be located
  inside its own card. For a bare value recover only an unambiguous containing
  sentence. Separate location, connectivity, relation and replacement checks.
  The local replacement routes require a scoped competing answer or two distinct
  sources and distinct statements for an explicitly requested year.
- Use a per-episode 128-entry LRU for exact BQL expressions or ordered fallback
  terms with the same depth. Re-execute tool state changes even on cache hits.
  Check all replayed observations and ranked identifiers against the log.
- The upstream deployment used a 131,072-token window. Switch on the second
  matching clipped answer field, estimated 75% context pressure, net spending at
  half the window, or three dry turns after at least twice top-k returns. New query
  terms and novel document-specific body terms reset the dry counter. The check
  is after the current response, so a single expensive cache miss can overshoot.
  Estimate incremental observation text using `o200k_base` plus 32 framing tokens.
  Allow at most one new answer or judgment of up to 512 output tokens.
- Report sensitivity at 25% and 75% spending thresholds and remove each of the
  four triggers individually. Disable direct coverage separately. Do not select
  a winning threshold using these comparisons. Inspect all identical blind first
  replies, including direct skips, only for the citation diagnostics.
- Pass only question text, visible evidence, previous searches, model output
  and current receipts to the policy. Do not use labels, scores, sample positions,
  hop counts, support IDs, future costs or answer lists. Seal decisions before
  scoring. Synthetic tests cover new names, reversed relations, negation, number
  truncation, conflicting sources, stream boundaries and mismatched replay.

## Reporting

Use the original exact match (EM) and token F1, counts of wrong-to-right and
right-to-wrong changes, prompt minus cache hits plus output tokens, search and
fetch actions and physical ranking counts. Show the candidate ceiling by checking
the archived independent proposals after sealing. Do not count string matches as
entailed relations. Distinguish historical receipts, the archive-equivalent cost
of the fixed path, known prefixes, and unpriced new requests. For an illustrative
uncached estimate use the encoded request text with the full output allowance,
not an API receipt or a hard bound. Report the cost concentration and how many
previously correct answers are exposed to fresh generation. No cash or new model
tokens are authorized for this study.
