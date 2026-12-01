"""The from-scratch numbers must match scipy.stats and the playground fixtures, and assert every math-section number."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "statistics.json"


def close(a, b, tol=1e-9):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def find_setting(settings: list, kind: str, **match) -> dict:
    for item in settings:
        if item["kind"] == kind and all(item.get(k) == v for k, v in match.items()):
            return item
    raise KeyError((kind, match))


def same_as_playgrounds(ours: dict) -> None:
    discrete = json.loads(FIXTURE.read_text(encoding="utf-8"))["discrete"]
    settings = discrete["settings"]

    b03 = find_setting(settings, "bernoulli", p=0.3)
    assert all(close(a, b) for a, b in zip(ours["bern_pmf"], b03["pmf"]))
    assert close(ours["bern_mean"], b03["mean"]) and close(ours["bern_var"], b03["variance"])

    bin10 = find_setting(settings, "binomial", n=10, p=0.3)
    assert all(close(a, b) for a, b in zip(ours["bin_pmf"], bin10["pmf"]))
    assert all(close(a, b) for a, b in zip(ours["bin_cdf"], bin10["cdf"]))
    assert close(ours["bin_mean"], bin10["mean"]) and close(ours["bin_var"], bin10["variance"])

    g03 = find_setting(settings, "geometric", p=0.3)
    assert all(close(a, b) for a, b in zip(ours["geom_pmf"][:3], g03["pmf"][:3]))
    assert close(ours["geom_mean"], g03["mean"]) and close(ours["geom_var"], g03["variance"])

    p3 = find_setting(settings, "poisson", rate=3)
    assert all(close(a, b) for a, b in zip(ours["pois_pmf"][:10], p3["pmf"][:10]))
    assert close(ours["pois_mean"], p3["mean"]) and close(ours["pois_var"], p3["variance"])

    bin100 = find_setting(settings, "binomial", n=100, p=0.03)
    assert close(ours["bin100_p3"], bin100["pmf"][3])


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    ours, lib = results["scratch"], results["library"]
    bern, binom, geom, pois = lib["bern"], lib["binom"], lib["geom"], lib["pois"]

    # 1. Counting: orderings, arrangements, combinations
    assert ours["order_4"] == math.factorial(4) == 24
    assert ours["arr_5_2"] == lib["arr_5_2"] == 20
    assert ours["comb_5_2"] == lib["comb_5_2"] == 10
    assert ours["comb_10_3"] == lib["comb_10_3"] == 120

    # 2. Bernoulli (p = 0.3, and maximum variance at p = 0.5)
    assert close(bern.pmf(1), 0.3) and close(bern.pmf(0), 0.7)
    assert close(bern.mean(), 0.3) and close(bern.var(), 0.21)
    assert round(math.sqrt(bern.var()), 4) == 0.4583
    assert close(0.5 * (1 - 0.5), 0.25)

    # 3. Binomial (n = 10, p = 0.3)
    assert close(0.3 ** 3, 0.027) and round(0.7 ** 7, 4) == 0.0824
    assert round(binom.pmf(3), 4) == 0.2668
    assert [round(float(binom.pmf(k)), 4) for k in range(4)] == [0.0282, 0.1211, 0.2335, 0.2668]
    assert round(float(binom.cdf(3)), 4) == 0.6496
    assert close(binom.mean(), 3.0) and close(binom.var(), 2.1)
    assert round(float(binom.std()), 4) == 1.4491

    # 4. Geometric (p = 0.3, starting at k = 1)
    assert close(geom.pmf(3), 0.147) and close(0.7 ** 2, 0.49)
    assert close(geom.cdf(3), 0.657) and close(1 - 0.7 ** 3, 0.657)
    assert round(float(geom.mean()), 4) == 3.3333
    assert round(float(geom.var()), 4) == 7.7778
    assert round(float(geom.std()), 4) == 2.7889

    # 5. Poisson (rate = 3) and binomial(100, 0.03) comparison
    assert round(math.exp(-3), 5) == 0.04979
    assert round(float(pois.pmf(2)), 4) == 0.2240
    assert [round(float(pois.pmf(k)), 4) for k in range(4)] == [0.0498, 0.1494, 0.2240, 0.2240]
    assert round(float(pois.cdf(3)), 4) == 0.6472
    assert close(pois.mean(), 3.0) and close(pois.var(), 3.0)
    assert round(float(pois.std()), 4) == 1.7321
    assert round(ours["bin100_p3"], 4) == 0.2275
    assert round(abs(ours["bin100_p3"] - float(pois.pmf(3))), 4) == 0.0034


def check(results: dict) -> None:
    ours, lib = results["scratch"], results["library"]
    same_as_playgrounds(ours)
    math_section_numbers(results)

    assert ours["arr_5_2"] == lib["arr_5_2"]
    assert ours["comb_5_2"] == lib["comb_5_2"]
    assert ours["comb_10_3"] == lib["comb_10_3"]
    assert close(ours["bern_mean"], lib["bern"].mean()) and close(ours["bern_var"], lib["bern"].var())
    assert close(ours["bin_pmf"][3], lib["binom"].pmf(3)) and close(ours["bin_cdf"][3], lib["binom"].cdf(3))
    assert close(ours["bin_mean"], lib["binom"].mean()) and close(ours["bin_var"], lib["binom"].var())
    assert close(ours["geom_pmf"][2], lib["geom"].pmf(3)) and close(ours["geom_cdf"][2], lib["geom"].cdf(3))
    assert close(ours["geom_mean"], lib["geom"].mean()) and close(ours["geom_var"], lib["geom"].var())
    assert close(ours["pois_pmf"][2], lib["pois"].pmf(2)) and close(ours["pois_cdf"][3], lib["pois"].cdf(3))
    assert close(ours["pois_mean"], lib["pois"].mean()) and close(ours["pois_var"], lib["pois"].var())
    assert abs(ours["draws"].mean() - lib["binom"].mean()) < 0.2
    assert abs(lib["draws"].mean() - lib["binom"].mean()) < 0.2
