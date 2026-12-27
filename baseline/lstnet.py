"""Section 2.3 of Zhou et al.: LSTNet with the settings of their Table 1 (float32, PyTorch).

48 convolution filters spanning the 6 input series, window 3, 64 recurrent units, skip length 1,
temporal attention, a linear autoregressive bypass and a sigmoid output of dimension 3.
The paper calls the recurrent cells LSTM, but the equations it prints are those of a GRU with a
ReLU candidate, so that is what is implemented.
"""
import torch
from torch import nn


class ReluGRUCell(nn.Module):
    def __init__(self, nin, nh):
        super().__init__()
        self.x = nn.Linear(nin, 3 * nh)
        self.hr = nn.Linear(nh, nh, bias=False)
        self.hu = nn.Linear(nh, nh, bias=False)
        self.hc = nn.Linear(nh, nh, bias=False)

    def forward(self, x, h):
        xr, xu, xc = self.x(x).chunk(3, -1)
        r = torch.sigmoid(xr + self.hr(h))
        u = torch.sigmoid(xu + self.hu(h))
        c = torch.relu(xc + r * self.hc(h))
        return (1 - u) * h + u * c


class LSTNet(nn.Module):
    WINDOW = 3

    def __init__(self, nin=6, filters=48, hidden=64, nout=3):
        super().__init__()
        self.hidden = hidden
        self.conv = nn.Linear(nin, filters)          # kernel height 6 = all input series
        self.gru = ReluGRUCell(filters, hidden)
        self.skip = ReluGRUCell(filters, hidden)     # skip length p = 1 (Table 1)
        self.att = nn.Linear(2 * hidden, hidden)
        self.fc = nn.Linear(2 * hidden, nout)
        self.ar = nn.Linear(self.WINDOW * nin, nout)

    def forward(self, x):                            # x: (batch, 3, 6)
        h = x.new_zeros(x.shape[0], self.hidden)
        s = h
        hs = []
        for t in range(self.WINDOW):
            c = torch.relu(self.conv(x[:, t]))
            h = self.gru(c, h)
            s = self.skip(c, s)
            hs.append(h)
        H = torch.stack(hs, 1)
        a = torch.softmax((H * h[:, None]).sum(-1) / self.hidden ** 0.5, 1)
        ctx = (a[..., None] * H).sum(1)
        hd = torch.tanh(self.att(torch.cat([ctx, h], -1)))
        return torch.sigmoid(self.fc(torch.cat([hd, s], -1)) + self.ar(x.flatten(1)))
