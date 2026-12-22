"""CPU tests for the Line 1 baseline runner with fake sampler and fake entailment."""

import pytest

from biprism.line1_baselines import K_SAMPLES, run_baselines, score_question


def _never(premise: str, hypothesis: str) -> bool:
    raise AssertionError("the entailment model was called")


def test_normalised_matches_never_call_the_entailment_model() -> None:
    samples = ["Paris", "paris.", "PARIS", "Paris", "The Paris"]
    scores = score_question(samples, _never)
    assert scores["self_consistency"] == 1.0
    assert scores["semantic_entropy"] == 0.0


def test_paraphrases_are_merged_only_when_entailment_holds_both_ways() -> None:
    def entails(a: str, b: str) -> bool:
        return {a, b} == {"a large tower in Paris", "the Eiffel Tower"}

    samples = [
        "the Eiffel Tower",
        "a large tower in Paris",
        "Lyon",
        "the Eiffel Tower",
        "Lyon",
    ]
    scores = score_question(samples, entails)
    assert scores["self_consistency"] == pytest.approx(0.6)  # 3 of 5 in one meaning cluster
    # Normalised-only sensitivity keeps the paraphrase apart: clusters 2, 2, 1 of 5.
    assert scores["self_consistency_normalized_only"] == pytest.approx(0.4)


def test_wrong_number_of_samples_is_rejected() -> None:
    with pytest.raises(ValueError):
        score_question(["a", "b"], _never)


def test_run_baselines_uses_the_sampler_once_per_question() -> None:
    calls = []

    def sampler(question: str) -> list[str]:
        calls.append(question)
        return ["Paris"] * K_SAMPLES

    rows = run_baselines(["q1", "q2"], sampler, _never)
    assert calls == ["q1", "q2"]
    assert [r["self_consistency"] for r in rows] == [1.0, 1.0]


def test_sampler_uses_a_seed_per_question_in_order() -> None:
    from biprism.line1_baselines import SAMPLE_SEED, sampler_from_generate

    seen = []

    def generate_k(question: str, k: int, seed: int) -> list[str]:
        seen.append((question, seed))
        return ["x"] * k

    sampler = sampler_from_generate(generate_k)
    sampler("q1")
    sampler("q2")
    assert seen == [("q1", SAMPLE_SEED), ("q2", SAMPLE_SEED + 1)]


def test_sampler_rejects_a_wrong_sample_count() -> None:
    import pytest

    from biprism.line1_baselines import sampler_from_generate

    sampler = sampler_from_generate(lambda q, k, s: ["only one"])
    with pytest.raises(ValueError):
        sampler("q")
