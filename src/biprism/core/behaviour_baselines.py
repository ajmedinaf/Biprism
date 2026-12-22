"""Black-box uncertainty baselines for Line 1: self-consistency and semantic entropy.

Both take k sampled answers to the same question and return a score for how uncertain the model
is. They use no internal state, so they are the comparison the internal readout must beat.

* ``self_consistency``: share of the most frequent answer cluster among the k samples
  (Wang et al., 2023). Higher means more consistent.
* ``semantic_entropy``: Shannon entropy, in nats, of the distribution of answer clusters over the k
  samples, where answers are grouped by a meaning-equivalence test (Farquhar et al., 2024). This is
  the discrete estimate: each sample weighs 1/k. Higher means more uncertain.

The equivalence test is a parameter. ``normalized_equivalence`` is a CPU-only default for short
factual answers (normalised string equality, the same normalisation as ``grading.normalize``).
An entailment-based test needs a model and is run on the lab machine, not here.

No model, GPU or dataset is used in this module. Inputs are plain strings.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from biprism.core.grading import normalize

Equivalence = Callable[[str, str], bool]


def normalized_equivalence(a: str, b: str) -> bool:
    """Two short answers are equivalent when their normalised forms are equal."""
    return normalize(a) == normalize(b)


@dataclass(frozen=True)
class Clustering:
    labels: tuple[int, ...]  # cluster index per sample, in order of first appearance
    sizes: tuple[int, ...]  # cluster sizes, same order


def cluster_answers(
    answers: Sequence[str], equivalent: Equivalence = normalized_equivalence
) -> Clustering:
    """Greedy clustering: a sample joins the first cluster whose representative it matches.

    The result depends on sample order only through first appearance, which is fixed by the
    sampling seed. Empty input is an error: a score needs at least one sample.
    """
    if not answers:
        raise ValueError("at least one sampled answer is required")
    reps: list[str] = []
    labels: list[int] = []
    for answer in answers:
        for index, rep in enumerate(reps):
            if equivalent(answer, rep):
                labels.append(index)
                break
        else:
            reps.append(answer)
            labels.append(len(reps) - 1)
    sizes = [labels.count(i) for i in range(len(reps))]
    return Clustering(tuple(labels), tuple(sizes))


def self_consistency(
    answers: Sequence[str], equivalent: Equivalence = normalized_equivalence
) -> float:
    """Share of the largest answer cluster among the samples, in (0, 1]."""
    clustering = cluster_answers(answers, equivalent)
    return max(clustering.sizes) / len(answers)


def semantic_entropy(
    answers: Sequence[str], equivalent: Equivalence = normalized_equivalence
) -> float:
    """Discrete semantic entropy in nats over the answer clusters. Zero when all samples agree."""
    clustering = cluster_answers(answers, equivalent)
    k = len(answers)
    entropy = 0.0
    for size in clustering.sizes:
        p = size / k
        entropy -= p * math.log(p)
    return entropy


def entailment_equivalence(entails: Callable[[str, str], bool]) -> Equivalence:
    """Bidirectional entailment equivalence, with the normalised-match shortcut.

    ``entails(premise, hypothesis)`` must return True when a natural-language inference model
    labels the pair as entailment. Two answers are equivalent when they entail each other, as in
    Farquhar et al. (2024). If they already match after normalisation, the model is not called.
    The model itself is supplied by the caller; this module does not load any checkpoint.
    """

    def equivalent(a: str, b: str) -> bool:
        if normalized_equivalence(a, b):
            return True
        return entails(a, b) and entails(b, a)

    return equivalent
