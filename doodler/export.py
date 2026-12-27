"""Write the model for the browser as 16-bit numbers: uv run python -m doodler.export --name rough"""

import argparse
import json
from pathlib import Path

import numpy as np

from doodler.evaluate import load
from doodler.train import ROOT


def export(model, words, out):
    out.mkdir(parents=True, exist_ok=True)
    s = model.state_dict()
    names = [f"gru.{k}_l{i}" for i in range(model.config["layers"]) for k in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")] + ["head.weight", "head.bias"]
    # A "something else" answer is left out: it caught 2% of unknown drawings. The rest then share 100%, as in evaluate.split_else.
    s["head.weight"], s["head.bias"] = s["head.weight"][: len(words)], s["head.bias"][: len(words)]
    np.concatenate([s[n].numpy().ravel() for n in names]).astype("<f2").tofile(out / "model.bin")
    (out / "model.json").write_text(json.dumps({"hidden": model.config["hidden"], "layers": model.config["layers"], "words": words}) + "\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--name", default="rough")
    a = a.parse_args()
    export(load(Path("runs") / a.name / "model.pt"), json.loads((ROOT / "words.json").read_text()), Path("demo/model"))
