"""Sentence-level constrained BIO decoding and a frozen-emission CRF.

The CRF learns start, end and transition scores from training data. Encoder
emissions remain frozen; unlike end-to-end CRF fine-tuning this isolates the
sequence-modeling contribution. Inference imposes legal BIO transitions.
"""

import math
from collections.abc import Sequence
from typing import Any

from .labels import LABEL2ID, LABELS


def legal_transition(previous: str | None, current: str) -> bool:
    """Reject an I-tag unless the preceding tag belongs to the same entity."""
    return not current.startswith("I-") or previous in (
        "B-" + current[2:],
        current,
    )


def viterbi_decode(
    emissions: Sequence[Sequence[float]],
    transitions: Sequence[Sequence[float]] | None = None,
    start: Sequence[float] | None = None,
    end: Sequence[float] | None = None,
) -> list[int]:
    """Find the highest scoring legal word-level BIO sequence.

    Scores can be logits or log probabilities; ties use the lowest label ID.
    Transition matrix indices are previous label, current label.
    """
    n = len(LABELS)
    transition = transitions if transitions is not None else [[0.0] * n for _ in LABELS]
    start = start if start is not None else [0.0] * n
    end = end if end is not None else [0.0] * n
    if (
        len(transition) != n
        or any(len(row) != n for row in transition)
        or len(start) != n
        or len(end) != n
        or any(len(row) != n for row in emissions)
    ):
        raise ValueError("Invalid BIO decoder dimensions.")
    if any(
        not math.isfinite(v)
        for row in [*transition, start, end, *emissions]
        for v in row
    ):
        raise ValueError("BIO scores must be finite.")
    if not emissions:
        return []
    scores = [
        start[j] + emissions[0][j] if legal_transition(None, tag) else -math.inf
        for j, tag in enumerate(LABELS)
    ]
    backpointers = []
    for emission in emissions[1:]:
        pointers = []
        updated = []
        for j, tag in enumerate(LABELS):
            candidates = [
                scores[i] + transition[i][j]
                if legal_transition(previous, tag)
                else -math.inf
                for i, previous in enumerate(LABELS)
            ]
            best = max(range(n), key=candidates.__getitem__)
            pointers.append(best)
            updated.append(candidates[best] + emission[j])
        scores = updated
        backpointers.append(pointers)
    path = [max(range(n), key=lambda j: scores[j] + end[j])]
    for pointers in reversed(backpointers):
        path.append(pointers[path[-1]])
    return list(reversed(path))


def crf_nll(
    emissions: Any, tags: Any, mask: Any, transitions: Any, start: Any, end: Any
) -> Any:
    """Mean linear-chain negative log likelihood for right-padded sentences.

    Training permits all transitions because noisy gold BIO sequences may be
    illegal. Padding is excluded; strict BIO legality is enforced at decoding.
    """
    import torch

    if (
        emissions.ndim != 3
        or emissions.shape[:2] != tags.shape
        or tags.shape != mask.shape
    ):
        raise ValueError("Expected aligned batch, time and label dimensions.")
    if not mask[:, 0].all() or (mask[:, 1:] & ~mask[:, :-1]).any():
        raise ValueError("CRF requires nonempty, right-padded sequences.")
    alpha = start + emissions[:, 0]
    safe_tags = tags.masked_fill(~mask, 0)
    current = safe_tags[:, 0]
    gold = start[current] + emissions[:, 0].gather(1, current[:, None]).squeeze(1)
    previous = current
    for t in range(1, emissions.shape[1]):
        current = safe_tags[:, t]
        next_alpha = torch.logsumexp(alpha[:, :, None] + transitions[None, :, :], dim=1)
        next_alpha = next_alpha + emissions[:, t]
        alpha = torch.where(mask[:, t, None], next_alpha, alpha)
        score = transitions[previous, current] + emissions[:, t].gather(
            1, current[:, None]
        ).squeeze(1)
        gold = gold + score * mask[:, t]
        previous = torch.where(mask[:, t], current, previous)
    return (torch.logsumexp(alpha + end, dim=1) - gold - end[previous]).mean()


def fit_crf(
    scores: Sequence[Sequence[Sequence[float]]],
    gold: Sequence[Sequence[str]],
    seed: int = 42,
    epochs: int = 3,
    batch_size: int = 32,
    learning_rate: float = 0.05,
) -> dict[str, Any]:
    """Fit a small trainable CRF on fixed training-only word emissions on CPU."""
    import random

    import torch

    if len(scores) != len(gold) or not scores:
        raise ValueError("CRF requires matching nonempty training data.")
    if (
        epochs < 1
        or batch_size < 1
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("Invalid CRF training configuration.")
    n = len(LABELS)
    emissions = []
    targets = []
    for rows, tags in zip(scores, gold, strict=True):
        if len(rows) != len(tags) or not tags:
            raise ValueError("CRF training rows must align with gold tags.")
        if any(len(row) != n for row in rows):
            raise ValueError("Invalid CRF emission width.")
        emissions.append(torch.tensor(rows, dtype=torch.float32))
        targets.append(torch.tensor([LABEL2ID[tag] for tag in tags], dtype=torch.long))
    transition = torch.nn.Parameter(torch.zeros(n, n))
    start = torch.nn.Parameter(torch.zeros(n))
    end = torch.nn.Parameter(torch.zeros(n))
    optimizer = torch.optim.Adam([transition, start, end], lr=learning_rate)
    rng = random.Random(seed)
    order = list(range(len(scores)))
    history = []
    for _ in range(epochs):
        rng.shuffle(order)
        total = 0.0
        for offset in range(0, len(order), batch_size):
            ids = order[offset : offset + batch_size]
            e = torch.nn.utils.rnn.pad_sequence(
                [emissions[i] for i in ids], batch_first=True
            )
            y = torch.nn.utils.rnn.pad_sequence(
                [targets[i] for i in ids], batch_first=True, padding_value=-100
            )
            loss = crf_nll(e, y, y.ne(-100), transition, start, end)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite CRF training loss.")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(ids)
        history.append(total / len(order))
    return {
        "labels": list(LABELS),
        "transitions": transition.detach().tolist(),
        "start": start.detach().tolist(),
        "end": end.detach().tolist(),
        "loss_history": history,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": seed,
        "encoder_frozen": True,
    }
