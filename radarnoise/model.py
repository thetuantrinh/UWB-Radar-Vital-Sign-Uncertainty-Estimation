"""VitalNet: a small 1D residual CNN per radar, (B, 16 bins, L) displacement -> RR and HR (Laplace mean, scale).

Input normalisation: each window divided by its overall std (log of that std is an extra input to the heads), so
the network sees shape, not the radar's absolute scale. Bins are input channels; time is convolved with dilated
residual blocks; an attention pool over time feeds two heads.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, cin, cout, stride, dil):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 7, stride, 3 * dil, dilation=dil)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 7, 1, 3, dilation=1)
        self.b2 = nn.BatchNorm1d(cout)
        self.skip = nn.Conv1d(cin, cout, 1, stride) if (cin != cout or stride != 1) else nn.Identity()

    def forward(self, x):
        h = F.gelu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        y = self.skip(x)
        return F.gelu(h + y[..., :h.shape[-1]])


class VitalNet(nn.Module):
    def __init__(self, k_bins=16, width=64, drop=0.1):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv1d(k_bins, w, 7, 1, 3), nn.BatchNorm1d(w), nn.GELU())
        self.blocks = nn.Sequential(Block(w, w, 1, 1), Block(w, w, 2, 2), Block(w, 2 * w, 2, 4),
                                    Block(2 * w, 2 * w, 2, 8), Block(2 * w, 4 * w, 2, 1))
        d = 4 * w
        self.att = nn.Sequential(nn.Conv1d(d, d // 4, 1), nn.Tanh(), nn.Conv1d(d // 4, 2, 1))
        self.drop = nn.Dropout(drop)
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(d + 1, d), nn.GELU(), nn.Linear(d, 2)) for _ in range(2)])

    def forward(self, disp):
        s = disp.std((-1, -2), keepdim=True) + 1e-6
        x = disp / s
        h = self.blocks(self.stem(x))                                              # (B, D, T')
        a = self.att(h).softmax(-1)                                                # (B, 2, T')
        pooled = torch.einsum("bdt,bkt->bkd", h, a)                                # (B, 2, D)
        ls = torch.log(s[:, 0])                                                    # (B, 1)
        out = {}
        for j, (k, mu0, sc, b0) in enumerate([("rr", 15.0, 6.0, 0.3), ("hr", 75.0, 15.0, 0.5)]):
            o = self.heads[j](self.drop(torch.cat([pooled[:, j], ls], -1))).float()
            out[f"{k}_mu"], out[f"{k}_b"] = mu0 + sc * o[:, 0], F.softplus(o[:, 1]) + b0
        return out
