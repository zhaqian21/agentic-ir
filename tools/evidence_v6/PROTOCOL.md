# V6 fixed-action development protocol

Lock this protocol, implementation and synthetic tests before evaluating the reused
100 questions. Do not fit parameters to the results. The two prior versions and
a six-question pilot informed the design. The 100 are development data. Leave the
independent candidate pool sealed. No external generations or index changes.

## Question-local policy

Run the pinned upstream SIEVE text loop 4794575 with #3 b57242a, #6 134fdc2,
#7 377c998 and #8 be49f87. Start from repaired V4 plus V5's long-repeat handling.
Retain V4's full first reads. No truncation of unique passages based on their
overlap with the question. Both the policy and the answer checker are blind to
benchmark ids, labels, support annotations, hop counts, other questions and
future actions. Document ids are only keys for provenance, equality and routing.

1. Before dispatch compare the proposed search with all earlier searches in this
   episode. Distinguish identical surface, ordered lexical alias, anchored semantic
   match, protected lookalike and fresh. Use local BGE-base-en-v1.5 at
   a5beb1e3e68b9ab74eb54cfd186867f64f240e1a, CPU float32 normalized CLS on the
   complete query with no instruction. No embedding for overlength input.
   Use a fixed high cosine floor of 0.90, a shared non-relation concept and
   Jaccard at least one half for semantic matches. Check k, proper names,
   numbers, quoted text, operators, fields, polarity, direction and relationship
   cues. A near match never suppresses a search. No corpus vectors are used.
2. An execution shortcut requires identical translated query and k with a
   previously validated nonempty table. Reconstruct the surface header and
   restore last_hits for A-B-A. Reuse a single successful direct read by resolved
   document and exact section. Preserve V5's known long diagnostic handling.
   Charge all other dispatches. Check byte equality on the historical tape and
   compare raw results between versions on the already-built Lucene index.
3. After each search distinguish first-seen documents, new titles or snippets on
   old documents, and new document/question concept pairs outside the title.
   Snippet equality is conservative. An overlapping but changed window counts
   as different even if a larger read contains it. A malformed or empty listing
   never counts as a confirmed stall. Keep any new evidence. Only suggest a
   pivot once when intent repeats, no new text is returned and the visible
   directory and fallback status give no new signal. Keep all raw actions.
4. Remove a repeated surface and its deterministic compiled echo from a
   successful header only if the adjacent assistant message carries that query.
   Group tables consisting entirely of V4 back-references, keeping their order
   and the earlier result/rank for each row. The original cards stay visible.
   Use at most one extra native body read, on a visible, unopened, anchored
   exact hit with uncovered question terms. Require a direct question-title
   match and relevant directory label, or a previously seen title with no new
   snippet or constraint at that source. Show a literal V5 gap-bearing excerpt
   of at most four snippet widths when available. A probe that produces no
   excerpt is still charged. Defer to earlier packing under a shifted window.
5. Check the historical proposed answer against separately attributed spans
   in the last prompt shown. Treat names of sources, titles alone and local
   co-occurrences cautiously. Distinguish linked, mention, missing and conflict.
   Check polarity, units, qualifiers, simple directed roles and explicit title
   bridges. Mixing incompatible witnesses yields a weak mention. Missing and
   conflict are review flags. The check is advisory, with no forced revision,
   rejection or extra model call. Report its false alerts on historical exact
   matches, and misses on historical nonmatches. A link is a local cue only.

## Paired comparisons

Use the previous exact 100 in the same order, including both partial repaired
prefixes, no forced close or replacements. Fix the model proposals, raw SIEVE
observations, ranks, 100-step cap, prompt template and budgets. Keep unrequested
tails separate. Evaluate repaired V4, complete V5 and V6. Reconcile prior per-case
counters before reporting. Also isolate no dense comparison, no probe, no packing,
no coach and no additional memoization. These are prespecified ablations, never
a search for a best post-hoc variant.

* Sum all o200k_base message-content tokens across actual recorded requests,
  and separately count changed suffixes after the longest shared whole-message
  prefix. Record differences from the source and fixed V4. No estimates of
  service billing or new answer accuracy from changed prompts.
* Compare logical actions, dispatched searches, dispatched explicit reads,
  side reads, actual local ranking calls and paired elapsed tool-loop time.
  Count wall time separately from unobserved answer generation. Run the real
  BM25 check independently with all three arms and rotated order. Preserve
  the archived rankings as primary if they differ from local reruns.
* Audit whether a pre-query flag predicts no new text on a valid table.
  Compare raw cosine, literal identity, lexical aliases and guarded semantics.
  Report new pages, first-seen annotated pages, changed windows on familiar
  pages and new source-concept links that a speculative skip would lose.
  Keep invalid responses separate. These outcomes do not label semantic truth.
* Check the set of visible (document, kind, text) fragments on every request
  against V4. Report final-request literal exposure, exposure on a support page,
  opened support coverage and rank recall. Never concatenate across gaps, count
  an echo, tool argument or document id, or infer correctness from a span.
* Only on the completed proposals evaluate all three views with the same
  consistency checker. Contrast the two-state review flag with an absence-only
  check and the stricter alternative of demanding a link. Keep all disagreements.
* Include paired gains, losses, ties, hop strata, complete-only sensitivity,
  exclusion of largest savings, and descriptive resampling of connected sets
  sharing original subquestions (20,000 draws, seed 42). Repeated development
  and fixed actions after the first changed prompt preclude generalization claims.
