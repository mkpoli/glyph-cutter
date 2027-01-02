"""Write a trained network for the browser: python export.py NAME, which reads NAME.pt and writes NAME.net.

The norms are folded into the convolutions. The file holds the length of its head in four bytes, the head and
the weights: for each convolution a scale and a bias for every output plane, then one signed byte a weight.
The head is JSON: the steps in order, which planes each reads (`x`) and writes (`y`), and which it frees."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from train import CB, IR, Net

name = sys.argv[1]
net = Net()
net.load_state_dict(torch.load(f"{name}.pt", map_location="cpu"))
net.eval()
steps, data, n = [], bytearray(), 1


def put(a):
    data.extend(a.tobytes())


def conv(c, bn, relu, x):
    global n
    w = c.weight.detach().numpy()
    o = w.shape[0]
    b = np.zeros(o, np.float32) if c.bias is None else c.bias.detach().numpy()
    if bn is not None:
        g = (bn.weight / (bn.running_var + bn.eps).sqrt()).detach().numpy()
        w = w * g[:, None, None, None]
        b = b * g + (bn.bias - bn.running_mean * torch.from_numpy(g)).detach().numpy()
    s = np.abs(w).reshape(o, -1).max(1) / 127
    s[s == 0] = 1
    q = np.rint(w / s[:, None, None, None]).astype(np.int8)
    put(s.astype(np.float32))
    put(b.astype(np.float32))
    put(q)
    data.extend(b"\0" * (-len(data) % 4))
    steps.append(
        {
            "op": "conv",
            "x": x,
            "y": n,
            "i": w.shape[1] * c.groups,
            "o": o,
            "k": c.kernel_size[0],
            "s": c.stride[0],
            "each": c.groups > 1,
            "relu": relu,
        }
    )
    n += 1
    return n - 1


def seq(m, x):
    global n
    if isinstance(m, CB):
        return conv(m[0], m[1], isinstance(m[2], torch.nn.ReLU), x)
    if isinstance(m, IR):
        y = seq(m.f, x)
        if m.add:
            steps.append({"op": "sum", "x": x, "y": y})
        return y
    for c in m:
        x = seq(c, x)
    return x


f = []
x = 0
for st in (net.s1, net.s2, net.s3, net.s4):
    x = seq(st, x)
    f.append(x)
y = seq(net.l[3], f[3])
for i in (2, 1, 0):
    z = seq(net.l[i], f[i])
    steps.append({"op": "double", "x": y, "y": z})
    y = seq(net.m[i], z)
y = conv(net.out, None, False, seq(net.h, y))
last = {}
for k, s in enumerate(steps):
    last[s["x"]] = k
    last[s["y"]] = k
for k, s in enumerate(steps):
    s["free"] = [t for t, v in last.items() if v == k and t != y]
head = json.dumps({"steps": steps, "out": y}).encode()
head += b" " * (-len(head) % 4)
Path(f"{name}.net").write_bytes(np.uint32(len(head)).tobytes() + head + data)
print(len(head) + len(data) + 4, "bytes,", len(steps), "steps")
