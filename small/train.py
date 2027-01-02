"""Train the small character detector: depthwise blocks at strides 4 to 32, joined into one map of centres at
stride 4 with the size and offset of each box.

    python train.py NAME args.steps pages.jsonl [pages.jsonl ...]

Each file is a group that is drawn from equally often. README.md names the fields of a page."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

cv2.setNumThreads(1)
torch.set_num_threads(2)
SIDE, BATCH = 640, 12


class CB(nn.Sequential):
    def __init__(s, i, o, k=3, st=1, g=1, act=True):
        super().__init__(
            nn.Conv2d(i, o, k, st, k // 2, groups=g, bias=False),
            nn.BatchNorm2d(o),
            nn.ReLU(True) if act else nn.Identity(),
        )


class IR(nn.Module):
    """Inverted residual with a 5x5 or 3x3 depthwise kernel."""

    def __init__(s, i, o, st=1, e=3, k=3):
        super().__init__()
        s.add = st == 1 and i == o
        s.f = nn.Sequential(CB(i, i * e, 1), CB(i * e, i * e, k, st, i * e), CB(i * e, o, 1, act=False))

    def forward(s, x):
        return x + s.f(x) if s.add else s.f(x)


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        a, b, d, e, n = 24, 40, 80, 128, 48
        s.s1 = nn.Sequential(CB(1, 16, 3, 2), CB(16, 16, 3, 1, 16), CB(16, a, 3, 2), IR(a, a), IR(a, a))
        s.s2 = nn.Sequential(IR(a, b, 2, k=5), IR(b, b, k=5), IR(b, b))
        s.s3 = nn.Sequential(IR(b, d, 2, k=5), IR(d, d, k=5), IR(d, d, k=5), IR(d, d))
        s.s4 = nn.Sequential(IR(d, e, 2, k=5), IR(e, e, k=5), IR(e, e, k=5))
        s.l = nn.ModuleList(CB(i, n, 1) for i in (a, b, d, e))
        s.m = nn.ModuleList(nn.Sequential(CB(n, n, 5, 1, n), CB(n, n, 1)) for _ in range(3))
        s.h = nn.Sequential(CB(n, n, 5, 1, n), CB(n, n, 1), CB(n, n, 5, 1, n), CB(n, 2 * n, 1))
        s.out = nn.Conv2d(2 * n, 5, 1)
        nn.init.constant_(s.out.bias, 0)
        s.out.bias.data[0] = -4

    def forward(s, x):
        f = []
        for st in (s.s1, s.s2, s.s3, s.s4):
            x = st(x)
            f.append(x)
        y = s.l[3](f[3])
        for i in (2, 1, 0):
            y = s.m[i](s.l[i](f[i]) + F.interpolate(y, scale_factor=2, mode="nearest"))
        return s.out(s.h(y))


def load(files, held_out):
    """Training pages, one list of books for each file, without any held-out title in any edition."""
    groups = []
    for file in files:
        books = {}
        for page in map(json.loads, Path(file).read_text().splitlines()):
            named = page["title"] + page["book"]
            if page["split"] == "train" and page["boxes"] and not any(title in named for title in held_out):
                books.setdefault(page["book"], []).append(page)
        groups.append(list(books.values()))
    return groups


def gray(p):
    return np.memmap(p["gray"], np.uint8, "r", shape=(p["h"], p["w"]))


def sample(pages, rng):
    p = rng.choice(rng.choice(rng.choice(pages)))
    im = gray(p)
    b = np.array(p["boxes"], np.float32)
    med = float(np.median(np.sqrt(b[:, 2] * b[:, 3])))
    # At inference a page is brought so that its characters are about 24 to 48 px; train a little wider.
    s = rng.uniform(16, 60) / med if rng.random() < 0.75 else rng.uniform(0.45, 1.1)
    s = min(max(s, 0.25), 2.2)
    win = SIDE / s
    i = rng.randrange(len(b))
    cx, cy = b[i, 0] + rng.uniform(-0.4, 0.4) * win, b[i, 1] + rng.uniform(-0.4, 0.4) * win
    x0, y0 = cx - win / 2, cy - win / 2
    ax, ay = s * rng.uniform(0.88, 1.13), s * rng.uniform(0.88, 1.13)
    sh = rng.uniform(-0.02, 0.02)
    M = np.array([[ax, sh * s, -x0 * ax - sh * s * y0], [0, ay, -y0 * ay]], np.float32)
    bg = 128 if rng.random() < 0.3 else int(np.median(im[::16, ::16]))
    x = cv2.warpAffine(
        np.asarray(im), M, (SIDE, SIDE), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR, borderValue=bg
    ).astype(np.float32)
    if s < 0.8:
        x = cv2.GaussianBlur(x, (0, 0), 0.25 / s) if rng.random() < 0.5 else x
    ctr = b[:, :2] + b[:, 2:] / 2
    q = np.stack([ctr @ M[0, :2] + M[0, 2], ctr @ M[1, :2] + M[1, 2], b[:, 2] * ax, b[:, 3] * ay], 1)
    q = q[(q[:, 0] > 0) & (q[:, 0] < SIDE) & (q[:, 1] > 0) & (q[:, 1] < SIDE)]
    # Scans in black and white, and ink thinner or thicker than in the photographs.
    r = rng.random()
    if r < 0.12:
        x = cv2.erode(x, np.ones((2, 2), np.uint8))
    elif r < 0.2:
        x = cv2.dilate(x, np.ones((2, 2), np.uint8))
    if rng.random() < 0.3:
        blur = cv2.boxFilter(x, -1, (61, 61))
        x = np.where(x < blur - rng.uniform(8, 30), 0, 255).astype(np.float32)
        if rng.random() < 0.7:
            x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.4, 1.1))
    if rng.random() < 0.05:
        x = 255 - x
    x = 128 + (x - 128) * rng.uniform(0.5, 1.4) + rng.uniform(-40, 40)
    if rng.random() < 0.3:
        x += np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(2, 14), x.shape)
    return np.clip(x, 0, 255).astype(np.uint8), q


def targets(qs, n, dev):
    hm = torch.zeros(len(qs), n, n)
    idx, val = [], []
    for k, q in enumerate(qs):
        m = np.zeros((n, n), np.float32)
        for x, y, w, h in q / 4:
            ix, iy = min(int(x), n - 1), min(int(y), n - 1)
            sx, sy = max(w / 7, 0.6), max(h / 7, 0.6)
            r, t = int(3 * sx) + 1, int(3 * sy) + 1
            xs, ys = (
                np.arange(max(ix - r, 0), min(ix + r + 1, n)),
                np.arange(max(iy - t, 0), min(iy + t + 1, n)),
            )
            g = np.exp(-((xs - ix) ** 2)[None] / (2 * sx * sx) - ((ys - iy) ** 2)[:, None] / (2 * sy * sy))
            part = m[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
            np.maximum(part, g, out=part)
            # Each centre and the cells round it learn the box.
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if (
                        0 <= iy + dy < n
                        and 0 <= ix + dx < n
                        and (dx == dy == 0 or g.max() and abs(dx) * 4 < w * 4 / 4 and abs(dy) < h / 4)
                    ):
                        idx.append((k, iy + dy, ix + dx))
                        val.append((math.log(max(w, 0.5)), math.log(max(h, 0.5)), x - ix - dx, y - iy - dy))
        hm[k] = torch.from_numpy(m)
    return (
        hm.to(dev),
        torch.tensor(idx, device=dev).reshape(-1, 3),
        torch.tensor(val, device=dev, dtype=torch.float32).reshape(-1, 4),
    )


def loss(o, hm, idx, val):
    o = o.float()
    p = o[:, 0].sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = hm.ge(0.999)
    peaks = -(
        pos * (1 - p) ** 2 * p.log() + ~pos * (1 - hm) ** 4 * p**2 * (1 - p).log()
    ).sum() / pos.sum().clamp(min=1)
    g = o[idx[:, 0], 1:, idx[:, 1], idx[:, 2]]
    bw, bh, tw, th = g[:, 0].clamp(max=6).exp(), g[:, 1].clamp(max=6).exp(), val[:, 0].exp(), val[:, 1].exp()
    iw = (
        torch.min(g[:, 2] + bw / 2, val[:, 2] + tw / 2) - torch.max(g[:, 2] - bw / 2, val[:, 2] - tw / 2)
    ).clamp(min=0)
    ih = (
        torch.min(g[:, 3] + bh / 2, val[:, 3] + th / 2) - torch.max(g[:, 3] - bh / 2, val[:, 3] - th / 2)
    ).clamp(min=0)
    i = iw * ih
    iou = i / (bw * bh + tw * th - i + 1e-6)
    return peaks + (1 - iou).mean() * 2 + F.smooth_l1_loss(g, val) * 0.5


class D(torch.utils.data.IterableDataset):
    def __init__(s, pages):
        s.pages = pages

    def __iter__(s):
        w = torch.utils.data.get_worker_info()
        rng = random.Random(w.seed)
        while True:
            xs = [sample(s.pages, rng) for _ in range(BATCH)]
            yield np.stack([x for x, _ in xs]), *targets([q for _, q in xs], SIDE // 4, "cpu")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("steps", type=int)
    parser.add_argument("pages", nargs="+")
    args = parser.parse_args()
    dev = "cuda"
    net = Net().to(dev)
    ema = Net().to(dev)
    ema.load_state_dict(net.state_dict())
    print(args.name, sum(p.numel() for p in net.parameters()) / 1e6, "M", flush=True)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, args.steps, pct_start=0.05)
    pages = load(args.pages, json.loads((Path(__file__).parent / "held-out.json").read_text()))
    print([(len(group), sum(map(len, group))) for group in pages], "books and pages", flush=True)
    titles = sorted({page["title"] for group in pages for book in group for page in book})
    Path(f"{args.name}-titles.json").write_text(json.dumps(titles, ensure_ascii=False, indent=1) + "\n")
    t = time.time()
    run = 0
    for step, (x, hm, idx, val) in enumerate(
        torch.utils.data.DataLoader(D(pages), None, num_workers=2, prefetch_factor=2)
    ):
        x = torch.as_tensor(x).to(dev)[:, None].float().div(255).sub(0.5).mul(4)
        with torch.autocast("cuda", torch.bfloat16):
            o = net(x)
        error = loss(o, hm.to(dev), idx.to(dev), val.to(dev))
        opt.zero_grad()
        error.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5)
        opt.step()
        sched.step()
        run = run * 0.98 + error.item() * 0.02
        with torch.no_grad():
            k = min(0.999, step / (step + 200))
            for a, b in zip(ema.state_dict().values(), net.state_dict().values(), strict=True):
                a.lerp_(b, 1 - k) if a.dtype.is_floating_point else a.copy_(b)
        if step % 200 == 0:
            print(step, round(run, 3), round(time.time() - t), "s", flush=True)
        if step and step % 2000 == 0 or step == args.steps - 1:
            torch.save(ema.state_dict(), f"{args.name}.pt")
        if step == args.steps - 1:
            break
