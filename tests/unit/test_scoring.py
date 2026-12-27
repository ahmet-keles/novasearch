"""Relevance scoring, checked against numbers worked out by hand.

nDCG follows trec_eval, the scorer behind the published BEIR results: a
relevant document at rank r is worth grade / log2(r + 1), and the total is
divided by the best total any ranking could reach.
"""

import pytest

from benchmarks.scoring import QueryScore, documents_from_chunks, score_run

JUDGEMENTS = {
    "q1": {"a": 1, "b": 1},
    "q2": {"c": 1},
    "q3": {"d": 1},
}
RUN = {
    "q1": ["a", "x", "b"],
    "q2": ["x", "c"],
    "q3": [],
}


def test_hand_calculated_example() -> None:
    # q1: found at ranks 1 and 3 = 1/log2(2) + 1/log2(4) = 1 + 0.5 = 1.5
    #     best is ranks 1 and 2 = 1 + 1/log2(3) = 1 + 0.63093 = 1.63093
    #     nDCG = 1.5 / 1.63093 = 0.91972
    # q2: found at rank 2 = 0.63093, best is 1, nDCG = 0.63093
    # q3: nothing returned = 0
    # mean = (0.91972 + 0.63093 + 0) / 3 = 0.51688
    report = score_run(JUDGEMENTS, RUN, ndcg_at=10, recall_at=2)

    assert report.per_query["q1"].ndcg == pytest.approx(0.91972, abs=1e-5)
    assert report.per_query["q2"].ndcg == pytest.approx(0.63093, abs=1e-5)
    assert report.per_query["q3"] == QueryScore(ndcg=0.0, recall=0.0)
    assert report.ndcg == pytest.approx(0.51688, abs=1e-5)

    # Top 2 holds one of q1's two documents and all of q2's: (0.5 + 1 + 0) / 3
    assert report.recall == pytest.approx(0.5)
    assert report.queries == 3
    assert report.empty == 1


def test_a_question_missing_from_the_run_scores_zero() -> None:
    report = score_run(JUDGEMENTS, {"q2": ["c"]}, ndcg_at=10, recall_at=10)

    assert report.ndcg == pytest.approx(1 / 3)
    assert (report.queries, report.empty) == (3, 2)


def test_results_below_the_cutoff_do_not_count() -> None:
    run = {"q": ["x", "y", "a"]}

    report = score_run({"q": {"a": 1}}, run, ndcg_at=2, recall_at=2)

    assert (report.ndcg, report.recall, report.empty) == (0.0, 0.0, 0)


def test_the_best_possible_ranking_is_also_cut_off() -> None:
    judgements = {"q": {"a": 1, "b": 1, "c": 1}}

    report = score_run(judgements, {"q": ["a", "b"]}, ndcg_at=2, recall_at=2)

    assert report.ndcg == pytest.approx(1.0)
    assert report.recall == pytest.approx(2 / 3)


def test_grades_weigh_the_score_and_zero_means_not_relevant() -> None:
    # found: 1/log2(2) + 2/log2(3) = 2.26186, best: 2/log2(2) + 1/log2(3) = 2.63093
    judgements = {"q": {"minor": 1, "major": 2, "wrong": 0}}

    report = score_run(judgements, {"q": ["minor", "major"]}, ndcg_at=10, recall_at=10)

    assert report.ndcg == pytest.approx(0.85972, abs=1e-5)
    assert report.recall == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("judgements", "run", "message"),
    [
        ({}, {}, "no judged questions"),
        ({"q": {"a": 0}}, {"q": ["a"]}, "no relevant document"),
        ({"q": {"a": 1}}, {"other": ["a"]}, "without judgements"),
        ({"q": {"a": 1}}, {"q": ["a", "a"]}, "twice"),
    ],
)
def test_input_that_would_give_misleading_scores_is_refused(
    judgements, run, message
) -> None:
    with pytest.raises(ValueError, match=message):
        score_run(judgements, run, ndcg_at=10, recall_at=10)


def test_chunks_become_documents_at_the_rank_of_their_best_chunk() -> None:
    assert documents_from_chunks(["b", "a", "b", "c", "a"]) == ["b", "a", "c"]
