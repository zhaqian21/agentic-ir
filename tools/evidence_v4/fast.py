"""Complete per-question V4 adapter for SIEVE-BM25."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

from .listing import Listing, reuse_words
from .lucene import Explanations, scores_only
from .sieve import Session, episode


@dataclass(frozen=True)
class FastSession:
    run: Session
    listing: Listing
    explanations: Explanations

    @property
    def policy(self):
        return self.run.policy

    def stats(self):
        return dict(self.run.ranking.stats(), reused_cards=self.listing.hits,
                    prepared_cards=self.listing.misses, skipped_explanations=self.explanations.skipped)


@contextmanager
def fast_episode(base, workspace, *, max_steps=100, record=lambda event: None, count=None):
    with scores_only(workspace) as details, reuse_words(workspace) as listing:
        with episode(base, workspace, max_steps=max_steps, record=record, count=count) as run:
            yield FastSession(run, listing, details)
