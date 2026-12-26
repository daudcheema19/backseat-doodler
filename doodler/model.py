"""A GRU that reads a drawing one point at a time and guesses after every point."""

import torch
from torch import nn

FEATURES = 5


def features(p):
    """(batch, time, [x, y, new stroke]) in canvas units (0 to 1) to model inputs. Nothing here looks ahead."""
    xy, new = p[..., :2], p[..., 2:]
    step = torch.diff(xy, dim=1, prepend=xy[:, :1])
    return torch.cat([4 * step, 2 * (xy - xy[:, :1]), new], -1)


class Doodler(nn.Module):
    def __init__(self, classes=345, hidden=384, layers=2):
        super().__init__()
        self.config = dict(classes=classes, hidden=hidden, layers=layers)
        self.gru = nn.GRU(FEATURES, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, classes)

    def forward(self, p):
        return self.head(self.gru(features(p))[0])
