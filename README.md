# Backseat Doodler

Start drawing and it tells you what it thinks you're drawing, line by line. It knows 345 things, shows its top five guesses with
percentages, and updates them with every point you draw. Everything runs in the browser.

**[Try it](https://daudcheema.com/demos/backseat-doodler/)** · [How it works](https://daudcheema.com/projects/backseat-doodler/)

## Results

51,750 test drawings, 150 for each thing, cut at an exact share of their total line length:

| Share drawn | Right first guess | Right answer in the top five | What it says on average |
|---|---|---|---|
| 10% | 4.7% | 15.7% | 7.2% |
| 25% | 16.3% | 40.6% | 19.7% |
| 50% | 41.4% | 72.6% | 41.8% |
| 75% | 65.8% | 89.4% | 62.3% |
| 100% | 79.7% | 94.4% | 75.2% |

- **Sketches from another dataset:** on 16,080 TU-Berlin sketches of things it knows, the first guess is right 71.1% of the time once they are finished.
- **Too sure early on:** a quarter of the way in, it says 20% on average and is right 16% of the time.
- **It doesn't know what it doesn't know:** shown things it never learned, it is still at least 90% sure 6.1% of the time.
  Teaching it to answer "something else" failed: it did so for 2.2% of them, so the demo leaves that answer out.

This is the second version. The first got 76.3% on finished drawings and 41.6% at half drawn; its full results are in `results/full-*.json`, and these are in
`results/v2-*.json`.

## How it works

Drawings are lists of pen points, not pictures. A recurrent network (GRU, two layers of 640) reads one point at a time and makes a guess
after each, so guessing early is part of the training and not an extra step. It trained for 90 minutes on an RTX 4080,
on 18.5 million drawings, learning from both the right answers and a larger model trained for two hours first.

The browser runs it in plain JavaScript with 16-bit weights, an 8 MB download. Only new points are read, so guesses keep up with the pen.

## Run it

Needs [uv](https://docs.astral.sh/uv/).

```
uv sync --all-groups
python3 -m http.server -d demo                      # the demo, at http://localhost:8000

uv run python -m doodler.data                       # download part of Quick, Draw! and pack it
uv run python -m doodler.train --minutes 45         # a rough model on CPU
uv run python -m doodler.evaluate --name rough
uv run python -m doodler.export --name rough        # write it into demo/model

uv run pytest                                       # the browser tests need Playwright's Chromium
```

`doodler/train_gpu.py` trains the full model and needs PyTorch with CUDA. `scripts/improve.sh` trains the current version: a large
teacher, then the smaller model that learns from it.

## Layout

| Path | What |
|---|---|
| `doodler/` | data, model, training, evaluation, export |
| `demo/` | the page and the model |
| `results/` | full test results |
| `tests/` | the model, training, and the browser version against Python |

## Data and licence

- [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) by Google, CC BY 4.0: training and testing.
- [TU-Berlin sketches](https://doi.org/10.1145/2185520.2185540) by Eitz, Hays and Alexa (2012), CC BY 4.0: testing only.

Neither dataset is in this repo. The code is under the [MIT License](LICENSE).
