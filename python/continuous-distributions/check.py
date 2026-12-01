"""The from-scratch numbers must match scipy.stats and the playground fixtures, and assert every math-section number."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "statistics.json"


def close(a, b, tol=1e-6):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def find_setting(settings: list, kind: str, **match) -> dict:
    for item in settings:
        if item["kind"] == kind and all(item.get(k) == v for k, v in match.items()):
            return item
    raise KeyError((kind, match))


def same_as_playgrounds(ours: dict) -> None:
    settings = json.loads(FIXTURE.read_text(encoding="utf-8"))["continuous"]["settings"]

    u = find_setting(settings, "uniform", a=1, b=5)
    assert close(ours["unif_mean"], u["mean"], 1e-12) and close(ours["unif_var"], u["variance"], 1e-12)
    assert close(ours["unif_area"], u["intervals"][0]["area"], 1e-12)

    e = find_setting(settings, "exponential", rate=1)
    assert close(ours["exp_mean"], e["mean"], 1e-12) and close(ours["exp_var"], e["variance"], 1e-12)
    assert close(ours["exp_cdf1"], e["intervals"][0]["area"], 1e-12)

    g = find_setting(settings, "gamma", shape=3, rate=1)
    assert close(ours["gam_mean"], g["mean"], 1e-12) and close(ours["gam_var"], g["variance"], 1e-12)
    assert close(ours["gam_area"], g["intervals"][1]["area"], 1e-6)

    b = find_setting(settings, "beta", a=2, b=5)
    assert close(ours["beta_mean"], b["mean"], 1e-12) and close(ours["beta_var"], b["variance"], 1e-12)
    assert close(ours["area_simpson"](ours["beta_pdf"], 0.1, 0.6), b["intervals"][1]["area"], 1e-6)


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    ours, lib = results["scratch"], results["library"]
    unif, expon, gam, bet = lib["unif"], lib["expon"], lib["gam"], lib["bet"]

    # 1. Uniform on [1, 5] and narrow [2, 2.1]
    assert close(unif.pdf(2), 0.25, 1e-12) and close(ours["unif_area"], 0.5, 1e-12)
    assert close(unif.cdf(3.5), 0.625, 1e-12)
    assert close(unif.mean(), 3.0, 1e-12) and round(float(unif.var()), 4) == 1.3333
    assert round(float(unif.std()), 4) == 1.1547
    assert close(1 / (2.1 - 2.0), 10.0, 1e-12) and close(0.05 * 10.0, 0.5, 1e-12)

    # 2. Exponential (rate = 1) and memoryless property
    assert round(float(expon.pdf(1)), 4) == 0.3679
    assert round(float(expon.cdf(1)), 4) == 0.6321
    assert round(float(expon.sf(2)), 4) == 0.1353
    assert close(expon.sf(3) / expon.sf(1), expon.sf(2), 1e-12)
    assert round(float(expon.sf(3)), 4) == 0.0498 and round(float(expon.sf(1)), 4) == 0.3679
    assert close(expon.mean(), 1.0, 1e-12) and close(expon.var(), 1.0, 1e-12)
    # Rate = 2 example
    assert close(1 / 2, 0.5, 1e-12) and close(1 / 4, 0.25, 1e-12)

    # 3. Gamma (shape = 3, rate = 1)
    assert round(float(gam.pdf(2)), 4) == 0.2707
    assert round(float(gam.cdf(5) - gam.cdf(1)), 4) == 0.7950
    assert close(gam.mean(), 3.0, 1e-12) and close(gam.var(), 3.0, 1e-12)
    assert round(float(gam.std()), 4) == 1.7321

    # 4. Beta (a = 2, b = 5)
    assert close(math.factorial(1) * math.factorial(4) / math.factorial(6), 1 / 30, 1e-12)
    assert round(float(bet.pdf(0.2)), 4) == 2.4576
    assert round(float(bet.cdf(0.5) - bet.cdf(0.1)), 4) == 0.7764
    assert round(float(bet.mean()), 4) == 0.2857
    assert round(float(bet.var()), 4) == 0.0255
    assert round(float(bet.std()), 4) == 0.1597


def check(results: dict) -> None:
    ours, lib = results["scratch"], results["library"]
    same_as_playgrounds(ours)
    math_section_numbers(results)

    assert close(ours["unif_height"], lib["unif"].pdf(2), 1e-12)
    assert close(ours["unif_area"], lib["unif"].cdf(3.5) - lib["unif"].cdf(1.5), 1e-12)
    assert close(ours["exp_f1"], lib["expon"].pdf(1), 1e-12)
    assert close(ours["exp_cdf1"], lib["expon"].cdf(1), 1e-12)
    assert close(ours["exp_gt2"], lib["expon"].sf(2), 1e-12)
    assert close(ours["gam_f2"], lib["gam"].pdf(2), 1e-12)
    assert close(ours["gam_area"], lib["gam"].cdf(5) - lib["gam"].cdf(1), 1e-6)
    assert close(ours["beta_f02"], lib["bet"].pdf(0.2), 1e-12)
    assert close(ours["beta_area"], lib["bet"].cdf(0.5) - lib["bet"].cdf(0.1), 1e-6)
    assert abs(ours["unif_draws"].mean() - lib["unif"].mean()) < 0.2
    assert abs(ours["exp_draws"].mean() - lib["expon"].mean()) < 0.2
    assert abs(lib["beta_draws"].mean() - lib["bet"].mean()) < 0.05
