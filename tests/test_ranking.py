"""Where a named head stands among all heads at one checkpoint."""

import pytest

from mdarepro.ranking import read_scores, standing


def row(step, layer, head, induction):
    return {"step": step, "layer": layer, "head": head,
            "induction": induction, "prev_token": 0.0}


ROWS = [row(100, 0, 0, 0.9), row(200, 0, 0, 0.2), row(200, 1, 3, 0.7), row(200, 2, 1, 0.5)]


def test_reports_rank_and_score_of_the_named_head_and_the_top_head():
    result = standing(ROWS, step=200, layer=2, head=1, metric="induction")

    assert result == {"rank": 2, "score": 0.5, "heads": 3,
                      "top_layer": 1, "top_head": 3, "top_score": 0.7}


def test_only_the_requested_step_is_ranked():
    assert standing(ROWS, step=200, layer=0, head=0, metric="induction")["rank"] == 3


def test_tied_heads_share_a_rank():
    rows = [row(1, 0, 0, 0.5), row(1, 0, 1, 0.5)]

    assert standing(rows, step=1, layer=0, head=1, metric="induction")["rank"] == 1


def test_read_scores_parses_the_numbers_in_a_head_scores_csv(tmp_path):
    path = tmp_path / "head_scores.csv"
    path.write_text("step,layer,head,induction,prev_token\n200,2,1,0.5,0.25\n")

    assert read_scores(path) == [{"step": 200, "layer": 2, "head": 1,
                                  "induction": 0.5, "prev_token": 0.25}]


def test_missing_step_or_head_is_an_error():
    with pytest.raises(ValueError):
        standing(ROWS, step=999, layer=0, head=0, metric="induction")
    with pytest.raises(ValueError):
        standing(ROWS, step=200, layer=9, head=9, metric="induction")
