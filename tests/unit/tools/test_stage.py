from myrmidon.tools.stage import StageRunParams


def test_a_run_books_the_account_it_names():
    assert StageRunParams(stage="x", account="project_b").resources().account == "project_b"


def test_a_run_that_names_no_account_books_the_default_one():
    assert StageRunParams(stage="x").resources().account is None
