"""蒸馏：微调好的 DINOv3 当老师，教一个能在 CPU 上跑的小模型认品牌。

  python distill.py --teacher <timm 模型目录> --teacher-ckpt <train_foundation.py 存的 .pth，可给多个> \\
      --student yolo:<yolo26s-cls.pt>:320 --arch <12 类的 cls.pt> --fold 0 --out <目录> [--fix 品牌修正.json] [--alpha 0.7]

--student 也可以是 timm:<模型目录>:<尺寸>。--alpha 0 = 不用老师，同样的训练设置只学标注，作对照。
同一张增强后的图同时给老师和学生（老师看 448，学生看缩小后的），损失 = alpha × 和老师概率的 KL + (1 - alpha) × 标注的交叉熵。
五折时老师必须是同一折训练出来的，否则会漏题。轮数固定，取最后的 EMA。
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
from train_foundation import Data, Net

ORDER = sorted(CLASSES)      # YOLO 分类模型的类别按字母排


class Yolo(nn.Module):
    """YOLO 分类网络，输入 0–1 的图，输出按 CLASSES 顺序的 logits。"""

    def __init__(self, pretrained: str, arch: str):
        super().__init__()
        from ultralytics import YOLO
        self.net = YOLO(arch).model.float()
        w, own = YOLO(pretrained).model.float().state_dict(), self.net.state_dict()
        own.update({k: v for k, v in w.items() if k in own and v.shape == own[k].shape})
        self.net.load_state_dict(own)
        self.head = self.net.model[-1]
        nn.init.normal_(self.head.linear.weight, std=.01)
        nn.init.zeros_(self.head.linear.bias)
        self.net.requires_grad_(True)
        self.register_buffer("ix", torch.tensor([ORDER.index(c) for c in CLASSES]), persistent=False)

    def forward(self, x):
        for m in self.net.model[:-1]:
            x = m(x)
        h = self.head
        return h.linear(F.dropout(h.pool(h.conv(x)).flatten(1), .2, self.training))[:, self.ix]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--teacher-ckpt", nargs="+", default=[])
    ap.add_argument("--student", required=True)
    ap.add_argument("--arch")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fix")
    ap.add_argument("--data", default="data_merged")
    ap.add_argument("--alpha", type=float, default=.7)
    ap.add_argument("--temp", type=float, default=2.)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tsize", type=int, default=448)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    kind, path, size = a.student.rsplit(":", 2)
    size = int(size)
    name = f"kd-{Path(path).name.split('.')[0]}-{size}-a{a.alpha:g}{a.tag}-s{a.seed}-f{a.fold}"
    teachers = []
    for c in a.teacher_ckpt if a.alpha else []:
        body, mean, std = load(Path(a.teacher), a.tsize)
        t = Net(body)
        t.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(c, map_location="cpu").items()})
        teachers.append(t.eval().cuda().requires_grad_(False))
    if kind == "yolo":
        net, sm, ss = Yolo(path, a.arch).cuda(), torch.zeros(3, 1, 1), torch.ones(3, 1, 1)
    else:
        body, sm, ss = load(Path(path), size)
        net = Net(body).cuda()
    sm, ss = sm.cuda(), ss.cuda()
    if teachers:
        mean, std = mean.cuda(), std.cuda()
    big = a.tsize if teachers else size
    base = [T.ToImage(), T.ToDtype(torch.float32, scale=True)]
    tf = T.Compose([T.RandomResizedCrop(big, (.5, 1), (.85, 1.18), interpolation=3), T.RandomHorizontalFlip(), T.RandAugment(2, 8), *base])
    te = T.Compose([T.Resize((size, size), interpolation=2), *base])
    fix = json.loads(Path(a.fix).read_text()) if a.fix else {}
    train, test = [], []
    for f in sorted(Path(a.data).glob("brand/*/*/*.jpg")):
        y = f.parent.name
        if fold(f.stem) == a.fold:
            test.append((f, CLASSES.index(y)))
        else:
            y = fix.get(f.stem, y)
            if y is not None or teachers:           # 标注不可信的车：不看标注，只跟老师学
                train.append((f, CLASSES.index(y) if y else -1))
    dl = torch.utils.data.DataLoader(Data(train, tf), a.batch, shuffle=True, drop_last=True, num_workers=10, persistent_workers=True)
    opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if p.ndim > 1], "weight_decay": .05}, {"params": [p for p in net.parameters() if p.ndim <= 1], "weight_decay": 0}], lr=a.lr)
    ema, steps, it, t0 = copy.deepcopy(net).eval(), a.epochs * len(dl), 0, time.time()
    for e in range(a.epochs):
        net.train()
        tot = 0.
        for x, y in dl:
            x, y = x.cuda(non_blocking=True), y.cuda()
            for g in opt.param_groups:
                g["lr"] = a.lr * (min(1, (it + 1) / (3 * len(dl))) * .5 * (1 + math.cos(math.pi * it / steps)) + 1e-3)
            xs = x if big == size else F.interpolate(x, size=(size, size), mode="bilinear", antialias=True)
            with torch.autocast("cuda", torch.bfloat16):
                z = net((xs - sm) / ss).float()
                loss = F.cross_entropy(z, y, label_smoothing=.1, ignore_index=-1) if (y >= 0).any() else z.sum() * 0
                if teachers:
                    with torch.no_grad():
                        q = sum((t((x - mean) / std).float() / a.temp).softmax(1) for t in teachers) / len(teachers)
                    loss = (1 - a.alpha) * loss + a.alpha * a.temp ** 2 * F.kl_div((z / a.temp).log_softmax(1), q, reduction="batchmean")
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.)
            opt.step()
            it += 1
            m = min(.998, (1 + it) / (10 + it))
            with torch.no_grad():
                for p, q in zip(ema.state_dict().values(), net.state_dict().values()):
                    p.lerp_(q, 1 - m) if p.is_floating_point() else p.copy_(q)
            tot += loss.item()
        if e % 5 == 4 or e == 0:
            print(f"{e + 1}/{a.epochs} loss {tot / len(dl):.3f} {time.time() - t0:.0f}s", flush=True)
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in ema.state_dict().items()}, out / f"{name}.pth")
    if not test:
        return
    with torch.inference_mode():
        P = torch.cat([ema((x.cuda() - sm) / ss).float().softmax(1).cpu() for x, _ in torch.utils.data.DataLoader(Data(test, te), 64, num_workers=8)])
    res = {f.stem: {"y": CLASSES[y], "p": {c: round(v, 5) for c, v in zip(CLASSES, p)}} for (f, y), p in zip(test, P.tolist())}
    (out / f"{name}.json").write_text(json.dumps(res))
    print("判对", np.mean([max(r["p"], key=r["p"].get) == r["y"] for r in res.values()]), flush=True)


if __name__ == "__main__":
    main()
