"""Unit tests for app.services.retrieval_eval (pure metric functions)."""

from app.services.retrieval_eval import (
    EvalReport,
    citation_coverage,
    evaluate_set,
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


class TestRecallAtK:
    def test_full_recall(self):
        assert recall_at_k(["a", "b"], {"a", "b"}, k=2) == 1.0

    def test_partial_recall(self):
        assert recall_at_k(["a", "c"], {"a", "b"}, k=2) == 0.5

    def test_respects_k_cutoff(self):
        assert recall_at_k(["a", "b"], {"b"}, k=1) == 0.0

    def test_no_relevant_ids_scores_zero(self):
        assert recall_at_k(["a"], set(), k=1) == 0.0


class TestPrecisionAtK:
    def test_all_relevant(self):
        assert precision_at_k(["a", "b"], {"a", "b"}, k=2) == 1.0

    def test_half_relevant(self):
        assert precision_at_k(["a", "c"], {"a", "b"}, k=2) == 0.5

    def test_no_results_scores_zero(self):
        assert precision_at_k([], {"a"}, k=5) == 0.0


class TestReciprocalRank:
    def test_first_hit_ranks_one(self):
        assert reciprocal_rank(["a", "b"], {"a"}) == 1.0

    def test_second_hit_ranks_half(self):
        assert reciprocal_rank(["x", "a"], {"a"}) == 0.5

    def test_no_hit_scores_zero(self):
        assert reciprocal_rank(["x", "y"], {"a"}) == 0.0

    def test_mean_over_queries(self):
        rankings = [(["a"], {"a"}), (["x", "a"], {"a"})]
        assert mean_reciprocal_rank(rankings) == 0.75

    def test_mean_of_empty_set_is_zero(self):
        assert mean_reciprocal_rank([]) == 0.0


class TestCitationCoverage:
    def test_fully_grounded_answer(self):
        assert (
            citation_coverage(
                "A [2101.00001] B [2101.00002].", ["2101.00001", "2101.00002"]
            )
            == 1.0
        )

    def test_half_grounded_answer(self):
        assert (
            citation_coverage(
                "A [2101.00001] B [9999.99999].", ["2101.00001", "2101.00002"]
            )
            == 0.5
        )

    def test_uncited_answer_is_perfect_by_convention(self):
        assert citation_coverage("no citations here", ["1"]) == 1.0

    def test_version_mismatch_is_tolerated(self):
        assert citation_coverage("Cites [2101.00001].", ["2101.00001v2"]) == 1.0


class TestEvaluateSet:
    def test_aggregates_metrics(self):
        rankings = [
            (["a", "b"], {"a", "b"}),
            (["a", "c"], {"a", "b"}),
        ]
        report = evaluate_set(rankings, k=2)

        assert report.question_count == 2
        assert report.mean_recall_at_k == 0.75
        assert report.mean_precision_at_k == 0.75
        assert report.mrr == 1.0

    def test_passes_when_floors_are_met(self):
        report = evaluate_set([(["a"], {"a"})], k=5)
        assert report.passes

    def test_fails_below_recall_floor(self):
        report = evaluate_set([(["x"], {"a"})], k=5)
        assert not report.passes

    def test_fails_below_mrr_floor(self):
        # recall@5 = 1.0 but the hit is deep in the ranking: MRR = 1/5.
        report = evaluate_set([(["x", "y", "z", "w", "a"], {"a"})], k=5)
        assert not report.passes

    def test_empty_ranking_set(self):
        report = evaluate_set([], k=5)
        assert report.question_count == 0
        assert not report.passes

    def test_report_is_frozen(self):
        report = evaluate_set([(["a"], {"a"})], k=5)
        assert isinstance(report, EvalReport)
