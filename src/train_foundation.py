"""微调视觉大模型（DINOv3 / DINOv2，timm 格式）认品牌，作老师模型用。五折和 cv_labels.py 相同，可直接比较。

  python train_foundation.py <timm 模型目录> --fold 0 --size 448 --out <目录> [--fix 品牌修正.json] [--seed 0]
  python train_foundation.py <timm 模型目录> --fold -1 ...        # 不留折，全部拿来训练，存权重

做法：分层学习率（越靠前的层越小），标签平滑，权重滑动平均（EMA），轮数固定、取最后的 EMA，不用留出折挑轮次。
分类头 = CLS 向量 + 一个可学习的注意力池化（让它自己去找有用的图块，例如车标）。
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.v2 as T
from PIL import Image

from foundation_probe import CLASSES, fold, load


class Net(nn.Module):
    def __init__(self, body):
        super().__init__()
        d = body.num_features
        self.body, self.q, self.norm = body, nn.Parameter(torch.zeros(1, 1, d)), nn.LayerNorm(2 * d)
        self.att, self.head = nn.MultiheadAttention(d, 8, batch_first=True), nn.Linear(2 * d, 12)
        nn.init.trunc_normal_(self.q, std=.02)

    def forward(self, x):
        t = self.body.forward_features(x)
        if t.ndim == 4:                      # ConvNeXt：没有 CLS，用全图平均代替
            g = t.flatten(2).transpose(1, 2)
            t = g.mean(1, keepdim=True)
        else:
            g = t[:, self.body.num_prefix_tokens:]
        a = self.att(self.q.expand(len(x), -1, -1), g, g, need_weights=False)[0][:, 0]
        return self.head(self.norm(torch.cat([t[:, 0], a], 1)))


class Data(torch.utils.data.Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        f, y = self.items[i]
        return self.tf(Image.open(f).convert("RGB")), y


def layer_depth(body):
    """参数名 → 离输出有几层，用来给前面的层更小的学习率。"""
    if hasattr(body, "blocks"):
        n = len(body.blocks)
        return lambda k: n - int(k.split(".")[1]) if k.startswith("blocks.") else 1 if k.startswith("norm") else n + 1
    order = {k: i for i, k in enumerate(dict.fromkeys(".".join(k.split(".")[:4]) if ".blocks." in k else ".".join(k.split(".")[:2])
                                                      for k, _ in body.named_parameters() if k.startswith("stages.")))}
    n = len(order)
    return lambda k: (n - order[".".join(k.split(".")[:4]) if ".blocks." in k else ".".join(k.split(".")[:2])]) * 12 / n if k.startswith("stages.") else 0 if k.startswith("head") else 13


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--decay", type=float, default=.75)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="data/merged")
    ap.add_argument("--fix")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{Path(a.model).name.split('.')[0]}-{a.size}{a.tag}-s{a.seed}-f{a.fold}"
    fix = json.loads(Path(a.fix).read_text()) if a.fix else {}
    body, mean, std = load(Path(a.model), a.size)
    net = Net(body).cuda()
    norm = [T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(mean.flatten().tolist(), std.flatten().tolist())]
    tr_tf = T.Compose([T.RandomResizedCrop(a.size, (.55, 1), (.85, 1.18), interpolation=3), T.RandomHorizontalFlip(), T.RandAugment(2, 7), *norm, T.RandomErasing(.15, (.02, .1))])
    te_tf = T.Compose([T.Resize((a.size, a.size), interpolation=3), *norm])
    train, test = [], []
    for f in sorted(Path(a.data).glob("brand/*/*/*.jpg")):
        y = f.parent.name
        if fold(f.stem) == a.fold:
            test.append((f, CLASSES.index(y)))
        elif (y := fix.get(f.stem, y)) is not None:
            train.append((f, CLASSES.index(y)))
    dl = torch.utils.data.DataLoader(Data(train, tr_tf), a.batch, shuffle=True, drop_last=True, num_workers=8, persistent_workers=True)
    # 分层学习率：头 ×20，第 k 层 × decay^(层数-k)
    groups = {}
    depth = layer_depth(body)
    for k, p in net.named_parameters():
        d = depth(k[5:]) if k.startswith("body.") else 0
        s = 20 if not k.startswith("body.") else a.decay ** d
        groups.setdefault((s, p.ndim > 1), []).append(p)
    opt = torch.optim.AdamW([{"params": v, "lr": a.lr * s, "base": a.lr * s, "weight_decay": .05 if w else 0} for (s, w), v in groups.items()])
    ema, steps, it, t0 = copy.deepcopy(net).eval(), a.epochs * len(dl), 0, time.time()
    for e in range(a.epochs):
        net.train()
        tot = 0.0
        for x, y in dl:
            r = min(1, (it + 1) / (len(dl) * 1.0)) * (.5 * (1 + math.cos(math.pi * it / steps)) + 1e-3)
            for g in opt.param_groups:
                g["lr"] = g["base"] * r
            with torch.autocast("cuda", torch.bfloat16):
                loss = F.cross_entropy(net(x.cuda(non_blocking=True)), y.cuda(), label_smoothing=.1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            it += 1
            m = min(.998, (1 + it) / (10 + it))
            with torch.no_grad():
                for p, q in zip(ema.state_dict().values(), net.state_dict().values()):
                    p.lerp_(q, 1 - m) if p.is_floating_point() else p.copy_(q)
            tot += loss.item()
        print(f"{e + 1}/{a.epochs} loss {tot / len(dl):.3f} {time.time() - t0:.0f}s", flush=True)
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in ema.state_dict().items()}, out / f"{name}.pth")
    if a.fold < 0:
        return
    res = {}
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        P = torch.cat([ema(x.cuda()).float().softmax(1).cpu() for x, _ in torch.utils.data.DataLoader(Data(test, te_tf), 32, num_workers=8)])
    for (f, y), p in zip(test, P.tolist()):
        res[f.stem] = {"y": CLASSES[y], "p": {c: round(v, 5) for c, v in zip(CLASSES, p)}}
    (out / f"{name}.json").write_text(json.dumps(res))
    print("判对", np.mean([max(r["p"], key=r["p"].get) == r["y"] for r in res.values()]), flush=True)


if __name__ == "__main__":
    main()
