"""大模型打底值不值得做：冻结 DINOv3 / DINOv2，只取特征，上面训一层线性分类，用和 cv_labels.py 相同的五折比较。

  python foundation_probe.py feat <timm 模型目录> --size 512 --out <目录>     # 提特征（GPU），整车图 + 左右翻转
  python foundation_probe.py probe <目录> [--fix 品牌修正.json]               # 五折线性分类（GPU），输出和 cv_labels.py 同格式

特征 = CLS 向量 + 图块特征的平均和逐维最大（小车标只占几个图块，平均会冲淡，所以加最大值）。
线性层的正则强度在训练的那四折里再分一折挑，不看留出的那一折。
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CLASSES = ["YADEA", "AIMA", "TAILG", "NineBot", "Luyuan", "NIU", "Other", "Unknown", "XDAO", "SUNRA", "JINJIAN", "LIMA"]
fold = lambda stem: int(hashlib.md5(stem.rsplit("_", 1)[0].encode()).hexdigest(), 16) % 5


def load(d: Path, size: int):
    import timm
    from safetensors.torch import load_file
    c = json.loads((d / "config.json").read_text())
    vit = {"img_size": size, "dynamic_img_size": True} if c["architecture"].startswith("vit") else {}
    m = timm.create_model(c["architecture"], pretrained=False, num_classes=0, **vit)
    w = load_file(d / "model.safetensors")
    if "pos_embed" in w and hasattr(m, "pos_embed") and m.pos_embed is not None and w["pos_embed"].shape != m.pos_embed.shape:
        from timm.models.vision_transformer import checkpoint_filter_fn
        w = checkpoint_filter_fn(w, m)
    print(m.load_state_dict(w, strict=False))
    p = c["pretrained_cfg"]
    return m.eval().cuda(), torch.tensor(p["mean"]).view(3, 1, 1), torch.tensor(p["std"]).view(3, 1, 1)


class Crops(torch.utils.data.Dataset):
    def __init__(self, files, size, mean, std):
        self.f, self.s, self.m, self.d = files, size, mean, std

    def __len__(self):
        return len(self.f)

    def __getitem__(self, i):
        im = Image.open(self.f[i]).convert("RGB").resize((self.s, self.s), Image.BICUBIC)
        return (torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255 - self.m) / self.d


def feat(a) -> None:
    d = Path(a.path)
    m, mean, std = load(d, a.size)
    fs = sorted(Path(a.data).glob("brand/*/*/*.jpg"))
    out = []
    dl = torch.utils.data.DataLoader(Crops(fs, a.size, mean, std), a.batch, num_workers=12)
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        for x in dl:
            x = x.cuda()
            r = []
            for v in (x, x.flip(3)):
                t = m.forward_features(v)
                g = t[:, m.num_prefix_tokens:]
                r.append(torch.cat([F.normalize(z.float(), dim=1) for z in (t[:, 0], g.mean(1), g.amax(1))], 1))
            out.append(torch.stack(r, 1).half().cpu())
    np.savez(Path(a.out) / f"feat-{d.name.split('.')[0]}-{a.size}.npz", x=torch.cat(out).numpy(), k=[f.stem for f in fs], y=[f.parent.name for f in fs])


def fit(X, y, wd, steps=400):
    """带类别均衡的多类逻辑回归。X 含翻转增强。"""
    n = torch.bincount(y, minlength=12).float().clamp(min=1)
    w = (n.sum() / n) ** .5
    W = torch.zeros(X.shape[1], 12, device="cuda", requires_grad=True)
    b = torch.zeros(12, device="cuda", requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=steps, history_size=10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(X @ W + b, y, weight=w / w.mean()) + wd * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach()


def probe(a) -> None:
    fix = json.loads(Path(a.fix).read_text()) if a.fix else {}
    for f in sorted(Path(a.path).glob("feat-*.npz")):
        z = np.load(f)
        k, y0 = z["k"].tolist(), z["y"].tolist()
        X = torch.from_numpy(z["x"]).float().cuda()
        X = X / X.reshape(-1, X.shape[-1]).std(0).clamp(min=1e-4) / X.shape[-1] ** .5
        fo = torch.tensor([fold(s) for s in k]).cuda()
        t = [fix.get(s, b) for s, b in zip(k, y0)]
        ok = torch.tensor([b is not None for b in t]).cuda()
        y = torch.tensor([CLASSES.index(b) if b else 0 for b in t]).cuda()
        res = {}
        for h in range(5):
            tr, inner = ok & (fo != h), (h + 1) % 5
            best = None
            for wd in (1e-5, 1e-4, 1e-3, 1e-2):
                q = tr & (fo != inner)
                W, b = fit(X[q].flatten(0, 1), y[q].repeat_interleave(2), wd)
                v = ok & (fo == inner)
                s = F.cross_entropy(X[v].mean(1) @ W + b, y[v]).item()
                best = min(best or (9e9, 0), (s, wd))
            W, b = fit(X[tr].flatten(0, 1), y[tr].repeat_interleave(2), best[1])
            te = (fo == h).nonzero()[:, 0]
            P = (X[te] @ W + b).softmax(-1).mean(1).cpu().numpy()
            for i, p in zip(te.tolist(), P):
                res[k[i]] = {"y": y0[i], "p": {c: round(float(v), 5) for c, v in zip(CLASSES, p)}}
        name = f.stem.replace("feat-", "probe-") + ("-fix" if a.fix else "")
        (Path(a.path) / f"{name}.json").write_text(json.dumps(res))
        acc = np.mean([max(r["p"], key=r["p"].get) == r["y"] for r in res.values()])
        per = [np.mean([max(r["p"], key=r["p"].get) == c for r in res.values() if r["y"] == c]) for c in CLASSES]
        print(f"{name:52s} 判对 {acc:.4f}  各类平均 {np.mean(per):.4f}", dict(zip(CLASSES, np.round(per, 2).tolist())), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["feat", "probe"])
    ap.add_argument("path")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--data", default="data/merged")
    ap.add_argument("--out", default=".")
    ap.add_argument("--fix")
    a = ap.parse_args()
    {"feat": feat, "probe": probe}[a.task](a)
