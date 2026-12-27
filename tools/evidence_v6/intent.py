"""Pre-dispatch intent comparison. A high score never authorizes a cache hit."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re

from tools.evidence_v3.lexical import bare, clean, concepts, names, normalized

COSINE = 0.90
_PROTECTED = frozenset("""
not no none never neither without except exclude excluding only before after since until
older younger more fewer less over under above below between first last earliest latest
former current next previous left right north south east west from to by versus vs than
father mother son daughter husband wife sister brother parent child per total average
median mean daily monthly yearly annual capita married divorced maximum minimum
""".split())
_SYNTAX = re.compile(r'"[^"\n]*"|\[[^\]\n]*\]|\b(?:AND|OR|NOT|NEAR)\b|[()*<>!=+%$€£|/~^-]')
_NUMBER = re.compile(r"\b\w*\d[\w.,:/%-]*")
_RELATIONS = frozenset("""
birth death author creator director producer spouse parent occupation release foundation
role team city state county country award office population capital
""".split())


def signature(q):
    """Preserve name order, typed operands and directed or negative qualifiers."""
    q = clean(q)
    seq = normalized(bare(q)).split()
    entities = tuple(names(bare(q)))
    syntax = tuple(_SYNTAX.findall(q))
    typed = tuple(re.findall(r'(?:"[^"]+"|[\w.*-]+)\[[^]]*\]', q))
    limits = tuple(w for w in seq if w in _PROTECTED)
    rel = tuple(sorted(concepts(bare(q)) & _RELATIONS))
    directed = tuple(seq) if set(seq) & {"from", "to", "by", "than", "versus", "vs"} else ()
    return entities, syntax, typed, tuple(_NUMBER.findall(q)), limits, rel, directed


def ordered(q):
    return tuple(c for w in normalized(bare(q)).split() for c in sorted(concepts(w)))


@dataclass(frozen=True)
class Intent:
    kind: str = "fresh"
    prior: int = 0
    cosine: float | None = None
    dense_hit: bool = False

    @property
    def repeated(self):
        return self.kind in {"exact", "alias", "semantic"}


class Intents:
    """Online search-only state. Each vector depends solely on one query."""
    def __init__(self, encoder=None):
        self.encode = encoder
        self.history = []

    def predict(self, step, query, k):
        sig = signature(query)
        seq = ordered(query)
        words = set(seq)
        vec = self.encode(query) if self.encode else None
        best, level, dense = Intent(), (0, -2., 0), False
        for pos, text, size, old_sig, other, prev in self.history:
            sim = float(vec @ prev) if vec is not None and prev is not None else None
            close = sim is not None and sim >= COSINE
            dense |= close
            same = text == query
            alias = bool(seq) and seq == other
            common = words.intersection(other)
            # An embedding can bring in a paraphrase, but require a lexical anchor.
            grounded = bool(common - _RELATIONS) and 2 * len(common) >= len(words.union(other))
            if not (same or alias or close):
                continue
            if k != size or sig != old_sig or (not same and not alias and not grounded):
                kind, score = "protected", 1
            elif same:
                kind, score = "exact", 4
            elif alias:
                kind, score = "alias", 3
            else:
                kind, score = "semantic", 2
            priority = (score, -2. if sim is None else sim, pos)
            if priority > level:
                best, level = Intent(kind, pos, sim), priority
        self.history.append((step, query, k, sig, seq, vec))
        return Intent(best.kind, best.prior, best.cosine, dense)


class LocalBGE:
    """Use the existing frozen BGE-base-en-v1.5 directory. No hub fallback.

    Symmetric similarity uses normalized CLS without retrieval instructions.
    No vector is produced if the whole surface does not fit.
    """
    def __init__(self, directory):
        from pathlib import Path
        from transformers import AutoModel, AutoTokenizer
        path = Path(directory).resolve(strict=True)
        if not (path / "model.safetensors").is_file():
            raise FileNotFoundError("A local safetensors checkpoint is required")
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            path, use_safetensors=True, local_files_only=True).cpu().eval()
        self.limit = self.model.config.max_position_embeddings
        self.__call_cached = lru_cache(maxsize=1024)(self._encode)

    def _encode(self, text):
        import torch
        inputs = self.tokenizer(text, return_tensors="pt", truncation=False, verbose=False)
        if inputs["input_ids"].shape[-1] > self.limit:
            return None
        with torch.inference_mode():
            cls = self.model(**inputs).last_hidden_state[0, 0].float()
            v = (cls / cls.norm().clamp_min(1e-12)).numpy()
            v.setflags(write=False)
            return v

    def __call__(self, text):
        return self.__call_cached(text)
