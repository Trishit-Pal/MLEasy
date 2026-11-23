"""The snippets must use the data of the graph and show what the lesson says."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def check(results: dict) -> None:
    library, pytorch = results["library"], results["library_pytorch"]

    # the snippets make the noisy moons of the graph themselves: the first 80 points train, the last 80 are held back
    saved = json.loads((ROOT / "src" / "data" / "datasets" / "noisy-moons.json").read_text(encoding="utf-8"))
    rows = saved["train"] + saved["validation"]
    for snippet in (library, pytorch):
        assert np.allclose(snippet["points"], [[p["x"], p["y"]] for p in rows]), "not the noisy moons of the graph"
        assert list(snippet["group"]) == [p["label"] for p in rows]
    assert len(saved["train"]) == 80 and len(saved["validation"]) == 80

    # scikit-learn: without weight decay the network fits the training points far better than the held-back ones;
    # some weight decay gives a better validation loss; far too much is worse again
    decay = library["decay_results"]
    assert decay[0.0][0] < 0.05 and decay[0.0][1] > 3 * decay[0.0][0]
    best_alpha = min(decay, key=lambda alpha: decay[alpha][1])
    assert 0.0 < best_alpha < 10.0
    assert decay[10.0][0] > decay[1.0][0] > decay[0.1][0]          # more decay, worse fit of the training points

    # early stopping makes fewer passes and ends with a lower validation loss than training to the end
    assert library["early"][-1].n_iter_ < library["patient"][-1].n_iter_
    assert library["early_losses"][1] < library["patient_losses"][1]

    # PyTorch: without tricks the validation loss is far above the training loss; every trick brings it down
    plain = pytorch["results"]["no tricks"]
    assert plain[1] > 2 * plain[0]
    for name in ("weight decay 0.005", "dropout 0.2", "early stopping", "all four together"):
        assert pytorch["results"][name][1] < plain[1], name
    assert pytorch["results"]["early stopping"][2] < 1500
