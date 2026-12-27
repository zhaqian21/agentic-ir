# V10 | Evidence checks and long search chains

This branch implements a controller and tests it offline on the previous 100
MuSiQue questions. It recovers some rejected citations and avoids repeated BM25
ranking work. It does **not** demonstrate a gain in accuracy. Keep the original
draft as the reference. The longer-term risk is discarding the correct evidence
on the way to a cheaper final request.

The [protocol](PROTOCOL.md) and policy were frozen at `3a7d8b6`. The data are
the known development cohort from [PR 13](https://github.com/zhaqian21/agentic-ir/pull/13).
No new model or API calls. The two prior empty first attempts count as errors.

## Fixed-draft comparison

| Arm | Exact matches | Token F1 | Net tokens | Searches | Reads | Ranking calls |
|---|---:|---:|---:|---:|---:|---:|
| Shared draft | 30/100 | 45.56% | 1,865,303 | 1,187 | 227 | 1,481 |
| V8 | 28/100 | 44.64% | 2,125,101 | 1,270 | 302 | 1,594 |
| V9 | 30/100 | 45.56% | 2,026,511 | 1,190 | 230 | 1,486 |
| V10 fixed draft | 30/100 | 45.56% | 2,020,430 | 1,195 | 234 | 1,400 |

The first three rows are historical LongCat-2.6-Flash-Preview receipts on the
same SIEVE-BM25 draft with search argument repair. Each path counts the draft
once. Net tokens are uncached prompt plus completion. V10 uses the archived
costs of exactly matching first requests, with the historical cache state.
Offline generation spend is zero. On the 83 rows with no reserved-subquestion
overlap, the four exact match counts are 28, 26, 28 and 28. The two repairs in
the alternative 100-row panel do not change the primary exact match counts.

- [Citation recovery](citation.py) checks the cited card first. A short value may
  expand to its unambiguous source sentence. Subject, scope, direction, numeric
  signs, conflicting facts and entity completeness are checked separately.
  Of 60 rejected premise citations, 13 were fully located and 7 of these passed
  the subsequent structure and connectivity checks. This does not establish
  semantic entailment. No correct new candidate was proposed on a wrong draft.
- [Review](review.py) and [decisions](decision.py) skip the blind request on
  empty evidence or direct coverage. No direct skip occurred here. There were
  96 replayed first requests, eight supplemental searches and seven reads.
  No search added a new annotated support document. Five decisions request an
  independent check and retain the draft when called without a fresh judge.
  There were zero replacements. The fixed path costs 0.30% less than V9.
- [RankMemo](stream.py) caches immutable ranking responses per episode while
  preserving each logical action. 45 exact and 49 fallback requests were reused.
  All draft observations and result identifiers matched the stored tool record.
  The [replay adapter](offline.py) checks the complete initial request digest.
  The original history is never continued past a changed model input.

## Early exit and new adjudication

The full policy stops 14 drafts early and needs four further independent checks.
One of the five post-draft requests above is displaced. 82 results are resolved
with 28 correct. The 18 missing responses cannot be scored as if generated.
The archived path through those interventions costs 1,305,108 net tokens. It
uses 968 searches, 206 reads and 1,158 ranking calls. An illustrative 26,088
uncached serialized input tokens plus the full 9,216 output allowance would
give 1,340,412 tokens, about 28.14% below the draft. This is a scenario, not a
measurement. One item accounts for 35.96% of all displaced draft tokens.

**Post-hoc diagnostic.** For every changed prompt, after all decisions were
sealed, enumerate every contiguous substring up to 200 characters in each
eligible body. Score it using the original EM normalization. The archived
excerpts contain no markup tags. Relax all other citation and relation checks.
Allow yes/no for binary finishes and a correct draft fallback for adjudication.
Only two prompts can contain a correct span and one other can retain a correct
draft. This tightens the unconstrained 28–46 interval to **28–31 of 100**.
On the extension alone, the corresponding ceiling is 18/70 versus 19/70 for the
draft. The ceiling depends on this exact output interface and these excerpts.
The scoring-only diagnostic was added after the freeze and was never fed back
to policy code. No threshold was selected using scores.

## Recompute and inspect

From the repository root, use Python 3.11+ and the standard library.

```sh
python -m unittest discover -s tools/evidence_v10 -t .
python -m tools.evidence_v10.results
```

- [results.csv](results.csv) has 100 first attempts, and [supplement.csv](supplement.csv)
  has two alternate rows for missing drafts. Join on `num` and `supplement`.
  Prefixes `a/b/c/d/shadow` denote draft, V8, V9, fixed-draft V10 and the
  no-direct-coverage ablation. Costs and tools are increments over the draft.
  Rankings in the two V10 paths subtract shared `exact_hits` and `soft_hits`
  once. Scores and support-completion indicators describe the whole arm.
  State codes 0–5 denote absent, open, invalid, partial, gap and answer.
- [policies.csv](policies.csv) contains seven per-draft prefix variants. Policy
  codes follow `POLICIES` in [results.py](results.py). Triggers 0–4 are none,
  repeated field, pressure, spending and plateau. Prefix costs exclude all
  reviews. Add the fixed review cost only when there was no early exit.
- [feasibility.csv](feasibility.csv) contains only the 132 unresolved cases across
  all variants, including the two alternative records. Its extra fields are
  evaluation-only. A possible span does not imply that a model will select it.
- The private full replay also verifies each upstream model request, BM25 output,
  score and ledger. The exported aggregates can be rebuilt from these numeric
  tables. Replaying the original generations requires the private historical
  traces and the original environment. No question text, answers, private
  identifiers, tokens, checkpoints or raw traces are included.
