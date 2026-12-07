"""Writes reference answers from scikit-learn, NumPy, SciPy, pandas and PyTorch for the TypeScript tests.

Run from the project root:  node scripts/py.mjs scripts/make_fixtures.py

The browser algorithms in src/ml/ must agree with these numbers (see tests/ml/).
The generators live in scripts/fixtures/, one module per topic.
"""
from fixtures.advanced import advanced
from fixtures.classification import classification
from fixtures.common import FIXTURES, write
from fixtures.core import core
from fixtures.experiments import experiments
from fixtures.inference import inference
from fixtures.linear_regression import linear_regression
from fixtures.neural import neural
from fixtures.optimizers import optimizers
from fixtures.probability import probability
from fixtures.regression import regression
from fixtures.regularized import regularized
from fixtures.scaling import scaling
from fixtures.statistics import statistics
from fixtures.trees import trees
from fixtures.unsupervised import unsupervised

if __name__ == "__main__":
    FIXTURES.mkdir(parents=True, exist_ok=True)
    write("linear-regression.json", linear_regression())
    write("optimizers.json", optimizers())
    write("core.json", core())
    write("scaling.json", scaling())
    write("probability.json", probability())
    write("regression.json", regression())
    write("regularized.json", regularized())
    write("classification.json", classification())
    write("trees.json", trees())
    write("unsupervised.json", unsupervised())
    write("neural.json", neural())
    write("statistics.json", statistics())
    write("inference.json", inference())
    write("experiments.json", experiments())
    write("advanced.json", advanced())
