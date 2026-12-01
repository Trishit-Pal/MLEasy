"""The from-scratch numbers must match NumPy, SciPy and pandas, and the lists must be the ones the playgrounds use."""
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "statistics.json"


def close(a, b, tol=1e-9):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def same_lists_as_the_playgrounds(ours: dict) -> None:
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert ours["minutes"].tolist() == fixture["commute"]["values"], "the 9 travel times differ from the playground"
    assert ours["far"].tolist() == fixture["withFarAway"]["values"], "the far-away point differs from the playground"
    assert ours["hours"].tolist() == fixture["students"]["xs"] and ours["score"].tolist() == fixture["students"]["ys"]
    assert close(ours["skewness"], fixture["commute"]["skewness"]) and close(ours["r"], fixture["students"]["correlation"])


# numbers of the math section
def math_section_numbers(results: dict) -> None:
    import numpy as np
    from scipy import stats

    ours, lib = results["scratch"], results["library"]
    minutes, far = ours["minutes"], ours["far"]
    # 1. the middle
    assert np.sort(minutes).tolist() == [12, 14, 15, 16, 18, 18, 22, 25, 31] and len(minutes) == 9
    assert (9 - 1) // 2 == 4 and np.sort(minutes)[4] == 18 == ours["median"] and (np.sort(minutes) < 18).sum() == 4
    assert minutes.sum() == 171 and 171 / 9 == 19 == ours["mean"] and ours["modes"].tolist() == [18]
    assert (minutes == 18).sum() == 2 and all((minutes == v).sum() == 1 for v in minutes if v != 18)
    assert 10 // 2 - 1 == 4 and 10 // 2 == 5 and np.sort(far)[4] == np.sort(far)[5] == 18 and (18 + 18) / 2 == 18
    assert far.sum() == 231 == 171 + 60 and round(231 / 10, 1) == 23.1 == round(far.mean(), 10)
    assert round(far.mean() - ours["mean"], 10) == 4.1 and ours["quantile"](far, 0.5) - ours["median"] == 0
    # 2. range, variance and spread
    assert ours["value_range"] == 31 - 12 == 19
    assert ours["distances"].tolist() == [-7, -5, -4, -3, -1, -1, 3, 6, 12]
    assert (ours["distances"] ** 2).tolist() == [49, 25, 16, 9, 1, 1, 9, 36, 144] and (ours["distances"] ** 2).sum() == 290
    assert round(ours["var_n"], 2) == round(290 / 9, 2) == 32.22 and round(ours["sigma"], 2) == 5.68
    assert ours["var_n1"] == 290 / 8 == 36.25 and round(ours["s"], 2) == 6.02
    assert ((0 - 1) ** 2 + (2 - 1) ** 2) / 2 == 1 == ours["true_variance"] and len(ours["samples"]) == 4
    assert [((x - x.mean()) ** 2).sum() for x in ours["samples"]] == [0, 2, 2, 0] and 1 + 1 == 2
    assert 2 / 4 == 0.5 == ours["by_n"] and 4 / 4 == 1 == ours["by_n1"]
    # 3. percentiles and quartiles
    q = ours["quantile"]
    assert round(0.9 * 8, 10) == 7.2 and np.sort(minutes)[7] == 25 and np.sort(minutes)[8] == 31
    assert round(25 + 0.2 * (31 - 25), 10) == round(25 + 1.2, 10) == 26.2 == round(ours["p90"], 10)
    assert 0.25 * 8 == 2 and np.sort(minutes)[2] == 15 == ours["q1"] and 0.75 * 8 == 6 and np.sort(minutes)[6] == 22 == ours["q3"]
    assert 22 - 15 == 7 == ours["iqr"]
    assert np.sort(far).tolist() == [12, 14, 15, 16, 18, 18, 22, 25, 31, 60]
    assert 0.25 * 9 == 2.25 and np.sort(far)[2] == 15 and np.sort(far)[3] == 16 and 15 + 0.25 * (16 - 15) == 15.25 == ours["far_q1"]
    assert 0.75 * 9 == 6.75 and np.sort(far)[6] == 22 and np.sort(far)[7] == 25
    assert 22 + 0.75 * (25 - 22) == 22 + 2.25 == 24.25 == ours["far_q3"] and 24.25 - 15.25 == 9 == ours["far_iqr"]
    assert np.median(np.sort(minutes)[:4]) == (14 + 15) / 2 == 14.5 == np.percentile(minutes, 25, method="weibull")
    assert (minutes < ours["p90"]).sum() == 8   # about 90%: 8 of the 9 values lie below the 90th percentile
    # 4. the fences
    z_fence = stats.norm.ppf(0.75) + 1.5 * (stats.norm.ppf(0.75) - stats.norm.ppf(0.25))
    assert round(100 * 2 * stats.norm.sf(z_fence), 1) == 0.7   # share of a bell curve beyond the two fences
    assert 1.5 * 7 == 10.5 and 15 - 10.5 == 4.5 and 22 + 10.5 == 32.5 and minutes.min() == 12 and minutes.max() == 31
    assert minutes[(minutes < 4.5) | (minutes > 32.5)].size == 0
    assert 1.5 * 9 == 13.5 and 15.25 - 13.5 == 1.75 == ours["low_fence"] and 24.25 + 13.5 == 37.75 == ours["high_fence"]
    assert ours["outside"].tolist() == [60]
    # the IQR is 0 only when every value from the place of Q1 to the place of Q3 is equal: half equal is not enough
    half_equal = np.array([1, 2, 2, 3])
    assert q(half_equal, 0.75) - q(half_equal, 0.25) == 0.5 == np.percentile(half_equal, 75) - np.percentile(half_equal, 25)
    far_s = lib["pd"].Series(far).std()
    assert round(far.mean(), 1) == 23.1 and round(far_s, 2) == 14.15
    assert round((60 - 23.1) / 14.15, 2) == 2.61 == round(ours["far_z"][-1], 2) and ours["far_z"][-1] < 3
    # 5. skewness
    d = ours["distances"]
    assert round(ours["sigma"], 4) == 5.6765 and (d ** 3).tolist() == [-343, -125, -64, -27, -1, -1, 27, 216, 1728]
    assert (d[d < 0] ** 3).sum() == -561 and (d[d > 0] ** 3).sum() == 1971 and 1971 - 561 == 1410 == (d ** 3).sum()
    assert round(1410 / 9, 2) == 156.67 and round(5.6765 ** 3, 2) == 182.91 and round(ours["sigma"] ** 3, 2) == 182.91
    assert round(156.67 / 182.91, 3) == 0.857 == round(ours["skewness"], 3) and 1728 > 561
    assert 2 ** 3 == 8 and 1 ** 3 == 1
    assert (42 - minutes).tolist() == [30, 28, 27, 26, 24, 24, 20, 17, 11] and ours["mirrored"].tolist() == (42 - minutes).tolist()
    assert round(ours["skew"](ours["balanced"]), 10) == 0 and round(ours["skew"](ours["mirrored"]), 3) == -0.857
    assert np.mean(ours["balanced"]) == np.median(ours["balanced"]) == 20
    assert np.mean(ours["mirrored"]) == 23 and np.median(ours["mirrored"]) == 24 and ours["mean"] > ours["median"]
    assert round(lib["minutes"].skew(), 3) == 1.038 and round(lib["skewness"], 3) == 0.857
    # 6. kurtosis: a bell curve has 3; scipy.stats.kurtosis subtracts 3 (fisher=True, its default)
    assert stats.norm.stats(moments="k") == 0 and round(stats.kurtosis(minutes, fisher=False) - lib["kurtosis"], 10) == 3
    assert round(lib["kurtosis"], 2) == -0.27 and close(lib["kurtosis"], stats.kurtosis(minutes, fisher=True, bias=True))
    assert round(lib["minutes"].kurt(), 2) == 0.62 and close(lib["minutes"].kurt(), stats.kurtosis(minutes, bias=False))
    # 7. covariance
    hours, score = ours["hours"], ours["score"]
    assert hours.sum() == 15 and 15 / 5 == 3 and score.sum() == 350 and 350 / 5 == 70
    assert ours["dx"].tolist() == [-2, -1, 0, 1, 2] and ours["dy"].tolist() == [-20, 0, 10, 0, 10]
    assert (ours["dx"] * ours["dy"]).tolist() == [40, 0, 0, 0, 20] and (ours["dx"] * ours["dy"]).sum() == 60
    assert 60 / 4 == 15 == ours["cov"]
    assert np.cov(hours, score * 10)[0, 1] == 10 * ours["cov"]   # scores out of 1,000: ten times the covariance
    # 8. correlation
    assert (ours["dx"] ** 2).tolist() == [4, 1, 0, 1, 4] and (ours["dx"] ** 2).sum() == 10
    assert (ours["dy"] ** 2).tolist() == [400, 0, 100, 0, 100] and (ours["dy"] ** 2).sum() == 600
    assert round(ours["s_hours"], 4) == 1.5811 and 10 / 4 == 2.5 and round(ours["s_score"], 4) == 12.2474 and 600 / 4 == 150
    assert 2.5 * 150 == 375 and round(ours["s_hours"] * ours["s_score"], 3) == round(math.sqrt(375), 3) == 19.365
    assert round(15 / 19.365, 3) == 0.775 == round(ours["r"], 3)
    n_everywhere = (ours["dx"] * ours["dy"]).mean() / (np.std(hours) * np.std(score))
    assert abs(n_everywhere - ours["r"]) < 1e-12


def check(results: dict) -> None:
    import numpy as np
    from scipy import stats

    ours, lib = results["scratch"], results["library"]
    same_lists_as_the_playgrounds(ours)
    math_section_numbers(results)
    minutes = lib["minutes"]
    assert close(ours["mean"], minutes.mean()) and close(ours["median"], minutes.median())
    assert ours["modes"].tolist() == minutes.mode().tolist()
    # pandas .var() / .std() divide by n - 1; np.var / np.std divide by n
    assert close(ours["var_n1"], minutes.var()) and close(ours["s"], minutes.std())
    assert close(ours["var_n"], np.var(minutes)) and close(ours["sigma"], np.std(minutes))
    # straight-line interpolation, as np.percentile (method "linear") and pandas .quantile()
    for q, value in ((0.25, ours["q1"]), (0.75, ours["q3"]), (0.9, ours["p90"])):
        assert close(value, minutes.quantile(q)) and close(value, np.percentile(minutes, 100 * q))
    assert close(ours["far_q3"], np.percentile(ours["far"], 75)) and close(ours["far_q1"], np.percentile(ours["far"], 25))
    # the skewness divides by n, as scipy.stats.skew; pandas .skew() corrects for small samples and gives more
    assert close(ours["skewness"], lib["skewness"]) and close(ours["skewness"], stats.skew(ours["minutes"]))
    assert minutes.skew() > lib["skewness"] and close(minutes.skew(), stats.skew(minutes, bias=False))
    assert close(ours["skew"](ours["mirrored"]), stats.skew(ours["mirrored"])) and close(ours["skew"](ours["balanced"]), 0)
    # covariance divides by n - 1, as np.cov and pandas .cov(); the correlation as pandas .corr()
    students = lib["students"]
    assert close(ours["cov"], students.cov().loc["hours", "score"]) and close(ours["cov"], np.cov(ours["hours"], ours["score"])[0, 1])
    assert close(ours["r"], students.corr().loc["hours", "score"]) and close(ours["r"], stats.pearsonr(ours["hours"], ours["score"])[0])
    # the far-away point: the z-score with the spread that divides by n - 1, as pandas .std()
    far = lib["pd"].Series(ours["far"])
    assert close(ours["far_z"][-1], (60 - far.mean()) / far.std())
    # the text of "Reading the output": the histogram as a table, and the three findings
    table = lib["table"]
    assert lib["pd"].cut(table["minutes"], bins=[10, 15, 20, 25, 30, 35]).value_counts(sort=False).tolist() == [3, 3, 2, 0, 1]
    medians = table.groupby("transport")["minutes"].median()
    assert medians["walk"] == 14 == medians.min() and medians["bus"] == 23.5 and table["sleep"].isna().sum() == 1
    corr = table[["minutes", "sleep", "score"]].corr()
    assert round(corr.loc["minutes", "sleep"], 3) == -0.916 and round(corr.loc["minutes", "score"], 3) == -0.958
    both = table.dropna(subset=["sleep"])   # corr() uses only the rows where both columns have a value
    assert close(corr.loc["minutes", "sleep"], np.corrcoef(both["minutes"], both["sleep"])[0, 1])
    assert table["year"].mean() == 2 and close(lib["minutes"].std(), 6.020797, 1e-6)
    # missing values: pandas skips the empty cell (mean over 8 students), NumPy on the plain array does not
    sleep = table["sleep"]
    assert sleep.count() == 8 and close(sleep.mean(), sleep.dropna().sum() / 8) and round(sleep.mean(), 4) == 7.6875
    assert np.isnan(np.mean(sleep.to_numpy())) and not np.isnan(np.mean(sleep))
