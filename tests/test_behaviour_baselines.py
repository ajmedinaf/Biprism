"""CPU tests for the black-box baselines on synthetic answers (no model, GPU or dataset)."""

import math

import pytest

from biprism.behaviour_baselines import (
    cluster_answers,
    normalized_equivalence,
    self_consistency,
    semantic_entropy,
)


def test_normalized_equivalence_ignores_case_punctuation_and_articles() -> None:
    assert normalized_equivalence("The Eiffel Tower.", "eiffel tower")
    assert not normalized_equivalence("Paris", "London")


def test_all_samples_agree_gives_zero_entropy_and_full_consistency() -> None:
    answers = ["Paris"] * 5
    assert self_consistency(answers) == 1.0
    assert semantic_entropy(answers) == 0.0


def test_two_equal_clusters_give_log_two_entropy() -> None:
    answers = ["Paris", "Paris", "Lyon", "Lyon"]
    assert self_consistency(answers) == 0.5
    assert semantic_entropy(answers) == pytest.approx(math.log(2))


def test_five_distinct_answers_give_log_five_entropy() -> None:
    answers = ["a1", "a2", "a3", "a4", "a5"]
    assert semantic_entropy(answers) == pytest.approx(math.log(5))
    assert self_consistency(answers) == pytest.approx(0.2)


def test_clustering_uses_the_equivalence_function_passed_in() -> None:
    # A custom test that treats every answer as equivalent collapses everything into one cluster.
    everything_equal = lambda a, b: True  # noqa: E731
    clustering = cluster_answers(["x", "y", "z"], everything_equal)
    assert clustering.sizes == (3,)
    assert clustering.labels == (0, 0, 0)


def test_clustering_keeps_order_of_first_appearance() -> None:
    clustering = cluster_answers(["Lyon", "Paris", "lyon", "Paris"])
    assert clustering.labels == (0, 1, 0, 1)
    assert clustering.sizes == (2, 2)


def test_empty_input_is_an_error() -> None:
    with pytest.raises(ValueError):
        self_consistency([])
    with pytest.raises(ValueError):
        semantic_entropy([])


def test_k5_example_matches_hand_computation() -> None:
    # Clusters of sizes 3, 1, 1 out of k = 5.
    answers = ["Paris", "paris", "PARIS", "Lyon", "Nice"]
    expected = -(0.6 * math.log(0.6) + 2 * 0.2 * math.log(0.2))
    assert semantic_entropy(answers) == pytest.approx(expected)
    assert self_consistency(answers) == pytest.approx(0.6)


def test_entailment_equivalence_needs_both_directions() -> None:
    from biprism.behaviour_baselines import entailment_equivalence

    calls: list[tuple[str, str]] = []

    def entails(premise: str, hypothesis: str) -> bool:
        calls.append((premise, hypothesis))
        return (premise, hypothesis) == ("the Eiffel Tower", "a Paris landmark")

    eq = entailment_equivalence(entails)
    assert not eq("the Eiffel Tower", "a Paris landmark")  # only one direction holds
    assert calls  # the model was consulted


def test_entailment_shortcut_skips_the_model_when_normalised_answers_match() -> None:
    from biprism.behaviour_baselines import entailment_equivalence

    def must_not_be_called(premise: str, hypothesis: str) -> bool:
        raise AssertionError("model called for a normalised match")

    assert entailment_equivalence(must_not_be_called)("The Paris.", "paris")
