"""Hand-made average, spread and bell curve must match NumPy and SciPy; simulated shares must be near the exact chances."""
import math


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    import statistics
    from fractions import Fraction as F
    # 1. by counting: a die, three even outcomes
    assert [n for n in range(1, 7) if n % 2 == 0] == [2, 4, 6] and 3 / 6 == 0.5
    # 2. not, or, and
    assert 1 + 5 == 6 and F(1, 6) + F(5, 6) == 1 and 1 - F(1, 6) == F(5, 6)
    assert 1 + 1 == 2 and F(1, 6) + F(1, 6) == F(2, 6)
    coins = [(a, b) for a in ("heads", "tails") for b in ("heads", "tails")]
    assert len(coins) == 2 * 2 == 4 and coins.count(("heads", "heads")) == 1 * 1 == 1
    assert F(1, 2) * F(1, 2) == F(1, 4) == F(coins.count(("heads", "heads")), len(coins))
    # 3. conditional probability from the table of 100 emails
    assert 24 + 6 == 30 and 7 + 63 == 70 and 24 + 7 == 31 and 6 + 63 == 69 and 30 + 70 == 31 + 69 == 100
    assert 30 / 100 == 0.3 and round(24 / 31, 3) == 0.774 == round(results["scratch"]["chance_spam_given_free"], 3)
    assert 24 / 30 == 0.8 and 24 / 100 == 0.24 and 31 / 100 == 0.31 and round(0.24 / 0.31, 3) == 0.774
    # 4. Bayes' rule
    assert round(0.8 * 0.3, 10) == 0.24 and round(0.8 * 0.3 / 0.31, 3) == 0.774
    # 5. mean and spread of 2, 4, 4, 4, 5, 5, 7, 9
    values = [2, 4, 4, 4, 5, 5, 7, 9]
    assert sum(values) == 40 and 40 / 8 == 5 == results["library"]["mean"]
    distances = [v - 5 for v in values]
    assert distances == [-3, -1, -1, -1, 0, 0, 2, 4] and sum(distances) == 0
    assert [d ** 2 for d in distances] == [9, 1, 1, 1, 0, 0, 4, 16] and sum(d ** 2 for d in distances) == 32
    assert 32 / 8 == 4 and math.sqrt(4) == 2 == results["library"]["spread"]   # library.py uses np.std: divides by n
    # the "sample" spread divides by n - 1
    assert 8 - 1 == 7 and round(math.sqrt(32 / 7), 2) == 2.14 == round(statistics.stdev(values), 2)
    # 6. the bell curve at 170, mean 165 and spread 7, rounded step by step as in the text
    assert 170 - 165 == 5 and round(5 / 7, 3) == 0.714
    assert round(0.714 ** 2, 3) == 0.510 and round(-0.5 * 0.510, 3) == -0.255
    assert round(math.exp(-0.255), 3) == 0.775
    assert round(math.sqrt(2 * math.pi), 3) == 2.507 and round(7 * 2.507, 2) == 17.55 and round(1 / 17.55, 4) == 0.0570
    assert round(0.0570 * 0.775, 4) == 0.0442 and round(results["library"]["height_170"], 5) == 0.04416
    assert (165 - 7, 165 + 7, 165 - 2 * 7, 165 + 2 * 7, 165 + 3 * 7) == (158, 172, 151, 179, 186)
    within = [results["library"][k] for k in ("within_one", "within_two", "within_three")]
    assert round(100 * within[0]) == 68 and round(100 * within[1]) == 95 and round(100 * within[2], 1) == 99.7


def check(results: dict) -> None:
    math_section_numbers(results)
    ours, theirs = results["scratch"], results["library"]
    assert ours["mean"] == theirs["mean"] == 5.0, "average differs"
    assert math.isclose(ours["spread"], theirs["spread"]) and ours["spread"] == 2.0, "spread differs"
    assert math.isclose(ours["height_170"], theirs["height_170"], rel_tol=1e-12), "bell curve height differs from SciPy"
    # 100,000 random values give the exact chance to within about half a percentage point
    assert abs(ours["within_one"] - theirs["within_one"]) < 0.005, "simulated 1-spread share is far from the exact chance"
    assert abs(ours["within_two"] - theirs["within_two"]) < 0.005, "simulated 2-spread share is far from the exact chance"
    assert math.isclose(ours["chance_spam_given_free"], 24 / 31), "conditional chance is wrong"
