"""Minimal temporal-module example for the batch-dictionary interface.

Run from the repository root:

    python core/example_temporal.py
"""

import torch

from models import Container, Keys, require


class CausalMean(torch.nn.Module):
    def forward(self, data):
        require(data, Keys.PREDICTIONS, Keys.FEAT_LEN, who="CausalMean")
        x, n = data[Keys.PREDICTIONS], data[Keys.FEAT_LEN]
        y = torch.cat([x[:1], (x[1:] + x[:-1]) / 2], dim=0)
        t = torch.arange(x.size(0), device=x.device)[:, None]
        pad = t >= n.to(x.device)[None, :]
        return {Keys.PREDICTIONS: y.masked_fill(pad[..., None], 0),
                Keys.FEAT_LEN: n}

    # In build_corrnet, reuse the existing conv1d and classifier instances:
    # Container([conv1d, BiLSTM(args), CausalMean(), classifier])


if __name__ == "__main__":
    x = torch.arange(8.).reshape(4, 2, 1)
    n = torch.tensor([4, 2])
    out = Container([CausalMean()])({
        Keys.PREDICTIONS: x, Keys.FEAT_LEN: n
    })
    expected = torch.tensor([[0., 1.], [1., 2.], [3., 0.], [5., 0.]])
    assert torch.equal(out[Keys.PREDICTIONS].squeeze(-1), expected)
    assert torch.equal(out[Keys.FEAT_LEN], n)
    print("CausalMean passed")
