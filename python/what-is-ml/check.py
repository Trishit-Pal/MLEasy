"""The first program must give sensible answers for its three small tasks."""


def check(results: dict) -> None:
    r = results["first_program"]
    assert 70 < r["predicted_score"] < 85, "the predicted score for 6 hours should continue the upward trend"
    assert list(r["guesses"]) == ["spam", "normal"], "the two new emails were sorted wrongly"
    groups = list(r["groups"])
    assert groups[0] == groups[1] == groups[2], "the first three customers should be in one group"
    assert groups[3] == groups[4] == groups[5], "the last three customers should be in one group"
    assert groups[0] != groups[3], "the two kinds of customers should be in different groups"
