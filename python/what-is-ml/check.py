"""The first program must give sensible answers for its three small tasks, and the math section must calculate right."""
import math


# numbers of the math section
def math_section_numbers() -> None:
    # 1. the line of the playground: w = 0.771, b = 0.822
    w, b = 0.771, 0.822
    assert round(w * 5 + b, 2) == 4.68
    assert round(w * 6 + b, 2) == 5.45
    assert round(round(w * 6 + b, 2) - round(w * 5 + b, 2), 2) == 0.77
    assert w * 0 + b == 0.822
    # 2. errors and the mean squared error
    assert 2 + (-2) == 0 and 2 ** 2 == 4 and (-2) ** 2 == 4
    answers, first, second = [2, 4, 6], [3, 4, 4], [2, 4, 5]
    errors = [p - y for p, y in zip(first, answers)]
    assert errors == [1, 0, -2]
    assert [e ** 2 for e in errors] == [1, 0, 4]
    assert sum(e ** 2 for e in errors) == 5
    assert round(sum(e ** 2 for e in errors) / 3, 2) == 1.67
    errors = [p - y for p, y in zip(second, answers)]
    assert errors == [0, 0, -1]
    assert round(sum(e ** 2 for e in errors) / 3, 2) == 0.33
    # 3. the distance to the two centres
    assert round(math.sqrt((3 - 2) ** 2 + (3 - 2) ** 2), 2) == 1.41
    assert (3 - 6) ** 2 == 9 and (3 - 5) ** 2 == 4
    assert round(math.sqrt((3 - 6) ** 2 + (3 - 5) ** 2), 2) == 3.61


def check(results: dict) -> None:
    math_section_numbers()
    r = results["first_program"]
    assert 70 < r["predicted_score"] < 85, "the predicted score for 6 hours should continue the upward trend"
    assert list(r["guesses"]) == ["spam", "normal"], "the two new emails were sorted wrongly"
    groups = list(r["groups"])
    assert groups[0] == groups[1] == groups[2], "the first three customers should be in one group"
    assert groups[3] == groups[4] == groups[5], "the last three customers should be in one group"
    assert groups[0] != groups[3], "the two kinds of customers should be in different groups"
