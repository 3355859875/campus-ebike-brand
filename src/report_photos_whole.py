"""方法二报告里带照片的图和流程图：手写 SVG / HTML 排版，用 Chrome 转成 PDF（文字矢量，照片保留 JPEG）。

  uv run python src/report_photos_whole.py [图名 ...]      # 输出 report/图/<图名>.pdf，流程图另存 .svg（中文、英文各一份）
"""

import base64
import io
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from pipeline_whole import square_crop

ROOT = Path(__file__).resolve().parents[1]
OUT, PPT, WHOLE = ROOT / "report/图", ROOT / "report/展示PPT/图", ROOT / "结果/方法二/方法二-蒸馏-20261230"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
RED, GRAY, NAVY, INK, INK2 = "#d7263d", "#9aa1ac", "#1f4172", "#1c1e21", "#63676d"
CN = dict(YADEA="雅迪", AIMA="爱玛", TAILG="台铃", NineBot="九号", Luyuan="绿源", NIU="小牛", Other="其他", Unknown="看不出", XDAO="小刀",
          SUNRA="新日", JINJIAN="金箭", LIMA="立马")
FINAL = ["kd-s0", "kd-s1", "kd-s2"]
FONT = "font-family:'Arial Unicode MS','PingFang SC',sans-serif"


def uri(im, side=None, q=88):
    im = ImageOps.exif_transpose(Image.open(im)).convert("RGB") if not isinstance(im, Image.Image) else im
    if side:
        im = im.copy()
        im.thumbnail((side, side), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def pdf(name, body, w, h):
    html = f"<!doctype html><meta charset=utf-8><style>@page{{size:{w}px {h}px;margin:0}}*{{margin:0;box-sizing:border-box}}svg{{display:block}}body{{width:{w}px;{FONT};color:{INK}}}</style>{body}"
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "a.html"
        f.write_text(html, encoding="utf-8")
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", f"--user-data-dir={td}/p", "--no-pdf-header-footer", f"--print-to-pdf={OUT / name}.pdf", f.as_uri()],
                       check=True, capture_output=True, timeout=90)
    print("✓", name)


def cells(name, items, cols, w, cw, ih, th=62):
    """照片墙。items = [(图, 标题, 颜色)]。"""
    gap = (w - cols * cw) / max(cols - 1, 1)
    rows = -(-len(items) // cols)
    b = f"<div style='display:grid;grid-template-columns:repeat({cols},{cw}px);column-gap:{gap}px'>"
    for im, t, c in items:
        b += (f"<div style='height:{ih + th}px'><div style='height:{ih}px;display:flex;align-items:center;justify-content:center;background:#f4f6f9;border-radius:6px;overflow:hidden'>"
              f"<img src='{uri(im, int(max(cw, ih) * 3))}' style='max-width:100%;max-height:100%'></div>"
              f"<div style='font-size:20px;line-height:25px;padding-top:6px;text-align:center;color:{c}'>{t}</div></div>")
    pdf(name, b + "</div>", w, rows * (ih + th))


# ---------------------------------------------------------------- 流程图（中英文各一份）
T = {
    "zh": dict(use="使用", train="训练", photo="一张照片", a="模型 A：找车", a2="YOLO26n，输入 640", crop="整车裁剪", crop2="外扩 10%，补成正方形", b="模型 B：看整车认品牌", b2="YOLO26s × 3，输入 320",
               avg="三份概率取平均", out="框 + 品牌 + 分数", out2="分数 = 框置信度 × 概率", d1="合并后的整张照片", d1s="2377 张，只标车框", d2="整车图 + 品牌答案", d2s="3540 辆，不标车标在哪", l1="训练模型 A", l2="训练模型 B，教师 DINOv3 指导", names=CN),
    "en": dict(use="Inference", train="Training", photo="Input photo", a="Model A: find vehicles", a2="YOLO26n, input 640", crop="Whole-vehicle crop", crop2="10% margin, padded square", b="Model B: whole vehicle to brand", b2="YOLO26s-cls × 3, input 320",
               avg="Average of 3 outputs", out="Box + brand + score", out2="score = box conf. × prob.", d1="Merged full photos", d1s="2377 photos, vehicle boxes only", d2="Vehicle crops + brand answer", d2s="3540 vehicles, no logo boxes", l1="train model A", l2="train model B, guided by a DINOv3 teacher",
               names=dict(zip(CN, CN))),
}


def inside():
    """品牌模型内部：真实的中间特征图（由 展示PPT/工具/assets5.py 生成）。"""
    L = [("内-输入", "输入", "320×320×3"), ("内-层0-0", "第 1 段", "160×160×32"), ("内-层2-1", "第 2 段", "80×80×128"), ("内-层4-1", "第 3 段", "40×40×256"),
         ("内-层6-0", "第 4 段", "20×20×256"), ("内-层9-0", "第 5 段", "10×10×512"), ("内-汇总", "叠回原图", "对「立马」的贡献")]
    b = "<div style='display:flex;justify-content:space-between'>"
    for f, a, c in L:
        b += (f"<div style='width:168px'><img src='{uri(PPT / (f + '.jpg'))}' style='width:168px;height:168px;border-radius:5px;image-rendering:pixelated'>"
              f"<div style='text-align:center;font-size:19px;line-height:25px;padding-top:5px'>{a}<br><span style='color:{INK2};font-size:17px'>{c}</span></div></div>")
    pdf("品牌模型内部", b + "</div>", 1240, 228)


def case():
    """测试集里的一张图：最终版给出的框和概率。"""
    im = {}
    for r in json.loads((WHOLE / "逐框概率.json").read_text()):
        if r["s"] == "test" and r["d"] == "new" and r["c"] >= 0.3:
            p = dict(zip(r["names"], np.mean([r["p"][m] for m in FINAL], 0).tolist()))
            im.setdefault(r["im"], []).append((r["b"], r["c"], p))
    want = [("YADEA", 0.32), ("AIMA", 0.73), ("XDAO", 0.77)]
    for k, v in im.items():
        v = sorted(v, key=lambda t: t[0][0])
        got = [(max(p, key=p.get), c * max(p.values())) for _, c, p in v]
        if len(got) == 3 and all(a[0] == b[0] and abs(a[1] - b[1]) < 0.006 for a, b in zip(got, want)):
            return next((ROOT / "data/test/images").glob(k + ".*")), v
    raise SystemExit("没找到流程图用的测试图")


def flow():
    src, cars = case()
    full = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    ph, cr = uri(full, 1200), [uri(square_crop(full, b), 512) for b, _, _ in cars]
    for lang, t in T.items():
        s = [f"<svg xmlns='http://www.w3.org/2000/svg' xmlns:xlink='http://www.w3.org/1999/xlink' viewBox='0 0 1240 520' width='1240' height='520' style=\"{FONT}\">",
             f"<defs><marker id='h' viewBox='0 0 10 10' refX='8' refY='5' markerWidth='7' markerHeight='7' orient='auto-start-reverse'><path d='M0 0L10 5L0 10z' fill='{INK2}'/></marker></defs>"]

        def tx(x, y, v, z=15, c=INK, a="middle", w="normal"):
            z = round(z * (1.3 if lang == "zh" else 1.12), 1)       # 放进报告要缩小一半，字号得放大
            s.append(f"<text x='{x}' y='{y}' font-size='{z}' fill='{c}' text-anchor='{a}' font-weight='{w}'>{v}</text>")

        def ar(d, dash=False):
            s.append(f"<path d='{d}' fill='none' stroke='{INK2}' stroke-width='1.8' marker-end='url(#h)'{' stroke-dasharray=\"5 4\"' if dash else ''}/>")

        def box(x, y, w, h, f, st, r=12):
            s.append(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='{r}' fill='{f}' stroke='{st}' stroke-width='1.5'/>")

        def net(x, y, col, w=64):       # 一个小网络图案：三层圆点
            L = [(x, 3), (x + w / 2, 4), (x + w, 2)]
            P = [[(q, y + (i - (n - 1) / 2) * 13) for i in range(n)] for q, n in L]
            for A, B in zip(P, P[1:]):
                s.extend(f"<line x1='{a}' y1='{b}' x2='{c}' y2='{d}' stroke='{col}' stroke-width='.7' opacity='.55'/>" for a, b in A for c, d in B)
            s.extend(f"<circle cx='{a}' cy='{b}' r='4' fill='{col}'/>" for A in P for a, b in A)

        tx(0, 24, t["use"], 17, NAVY, "start", "bold")
        # 照片
        W, H = 250, 250 * full.height / full.width
        s.append(f"<image href='{ph}' x='0' y='80' width='{W}' height='{H}'/>")
        for b, c, _ in cars:
            s.append(f"<rect x='{b[0] * W}' y='{80 + b[1] * H}' width='{(b[2] - b[0]) * W}' height='{(b[3] - b[1]) * H}' fill='none' stroke='{NAVY}' stroke-width='2.5'/>")
        tx(W / 2, 62, t["photo"])
        ar(f"M{W + 8} {80 + H / 2}H292")
        # 模型 A
        box(296, 108, 176, 130, "#eaf0f8", NAVY)
        tx(384, 134, t["a"], 14.5, NAVY, w="bold")
        net(352, 178, NAVY)
        tx(384, 224, t["a2"], 12.5, INK2)
        ar("M476 173H508")
        # 裁剪
        tx(570, 32, t["crop"])
        tx(570, 49, t["crop2"], 12, INK2)
        for i, c in enumerate(cr):
            s.append(f"<image href='{c}' x='520' y='{60 + i * 88}' width='82' height='82'/><rect x='520' y='{60 + i * 88}' width='82' height='82' fill='none' stroke='#c9cdd3'/>")
            ar(f"M608 {101 + i * 88}H652")
        # 模型 B
        box(656, 60, 216, 258, "#fdeef0", RED)
        tx(764, 84, t["b"], 14 if lang == "zh" else 12.5, RED, w="bold")
        for i in range(3):
            box(682, 98 + i * 58, 164, 50, "white", "#f3b6be", 8)
            net(732, 123 + i * 58, RED)
        tx(764, 288, t["b2"], 12.5, INK2)
        tx(764, 307, t["avg"], 12.5, INK2)
        # 概率条
        for i, (b, c, p) in enumerate(cars):
            y = 60 + i * 88
            ar(f"M876 {y + 41}H908")
            for j, (k, v) in enumerate(sorted(p.items(), key=lambda q: -q[1])[:3]):
                col = GRAY if j else RED
                tx(972, y + 21 + j * 24, t["names"][k], 12.5, INK if not j else INK2, "end")
                s.append(f"<rect x='980' y='{y + 9 + j * 24}' width='{max(v * 86, 1.5):.1f}' height='15' rx='2' fill='{col}'/>")
                tx(985 + v * 86, y + 21 + j * 24, f"{v:.2f}", 11.5, col, "start")
            k = max(p, key=p.get)
            ar(f"M1104 {y + 41}H1130")
            box(1136, y + 14, 104, 54, RED, RED, 8)
            tx(1188, y + 37, t["names"][k], 15, "white", w="bold")
            tx(1188, y + 57, f"{c:.2f}×{p[k]:.2f}={c * p[k]:.2f}", 11, "white")
        tx(1240, 32, t["out"], 15, a="end")
        tx(1240, 49, t["out2"], 12, INK2, "end")
        # 训练
        s.append("<line x1='0' x2='1240' y1='362' y2='362' stroke='#c9cdd3' stroke-dasharray='3 4'/>")
        tx(0, 392, t["train"], 17, NAVY, "start", "bold")
        box(236, 420, 296, 66, "#f4f6f9", "#c9cdd3")
        tx(384, 448, t["d1"])
        tx(384, 470, t["d1s"], 12.5, INK2)
        ar("M384 416V244", True)
        tx(394, 398, t["l1"], 13, NAVY, "start")
        box(610, 420, 308, 66, "#f4f6f9", "#c9cdd3")
        tx(764, 448, t["d2"])
        tx(764, 470, t["d2s"], 12.5, INK2)
        ar("M764 416V324", True)
        tx(774, 398, t["l2"], 13, RED, "start")
        s.append("</svg>")
        svg = "".join(s)
        n = "方法流程" if lang == "zh" else "方法流程-英文"
        (OUT / f"{n}.svg").write_text(svg, encoding="utf-8")
        pdf(n, svg, 1240, 520)


def heat():
    P = [("例-ebike_0403_b1", "TAILG", .86, .84), ("例-ebike_0206_b1", "AIMA", .93, .75), ("例-ebike_0270_b1", "XDAO", .88, .86), ("例-YADEA1", "YADEA", .91, .26),
         ("例-LIMA1", "LIMA", .90, .26), ("例-Luyuan2", "Luyuan", .59, .23), ("例-NineBot3", "NineBot", .90, .03)]
    items = [(PPT / f"{f}-原.jpg", CN[b], INK) for f, b, _, _ in P] + [(PPT / f"{f}-热.jpg", f"{p:.2f} → {max(p - d, 0):.2f}", RED) for f, b, p, d in P]
    cells("热力图案例", items, 7, 1240, 168, 168, 40)


def cover_case():
    c = json.loads((WHOLE / "挡车标测试.json").read_text())["汇总"]
    cells("挡车标示例", [(PPT / "挡-orig.jpg", "不挡", INK), (PPT / "挡-else.jpg", "挡住同样大小的别处", INK2), (PPT / "挡-logo.jpg", "挡住车标", RED)], 3, 760, 240, 240, 38)


def tests():
    cells("测试集结果", [(PPT / f"测试-{i}.jpg", "", INK) for i in range(6)], 3, 1240, 406, 305, 10)


def wrong():
    E = json.loads((WHOLE / "判错的车.json").read_text())
    V = {p.stem: p for p in (ROOT / "data/teacher_val/images").iterdir()}
    it = []
    for i in (1, 10, 0, 5, 6, 3, 8, 31, 28, 22, 24, 4):
        s, b, g, p, c = E[i]
        im = ImageOps.exif_transpose(Image.open(V[s])).convert("RGB")
        it.append((square_crop(im, b), f"实际 {CN[g]}<br><span style='color:{RED}'>判成 {CN[p]} {c:.2f}</span>", INK))
    cells("判错案例", it, 6, 1240, 198, 198, 64)


def missed():
    """评测集里方法一判成看不出、最终版判对的车，每个品牌取概率最高的一辆。"""
    from report_data_whole import N, load, match
    gt, cars, base1, _ = load()
    b1 = {im: [(b, 1.0, k) for b, k, _ in v] for im, v in base1.items()}
    from collections import defaultdict
    best = {}
    for g, x, o in zip(gt, match(gt, cars["new"]), match(gt, defaultdict(list, b1))):
        n = N[g[1]]
        if x is not None and o is not None and N[o[2]] == "Unknown" and x[2].argmax() == g[1] and n not in ("Other", "Unknown") and x[2].max() > best.get(n, (0,))[0]:
            best[n] = (float(x[2].max()), g[0], x[0])
    print("方法一看不出、最终版判对的品牌：", {k: round(v[0], 2) for k, v in best.items()})
    V = {p.stem: p for p in (ROOT / "data/teacher_val/images").iterdir()}
    it = [(square_crop(ImageOps.exif_transpose(Image.open(V[s])).convert("RGB"), b), f"{CN[k]} {c:.2f}", INK) for k, (c, s, b) in sorted(best.items(), key=lambda t: -t[1][0])]
    cells("方法一漏掉的车", it, 5, 1240, 236, 236, 40)


FIGS = {"方法流程": flow, "品牌模型内部": inside, "热力图案例": heat, "挡车标示例": cover_case, "测试集结果": tests, "判错案例": wrong, "方法一漏掉的车": missed}

if __name__ == "__main__":
    with ThreadPoolExecutor(3) as ex:
        for f in [ex.submit(FIGS[n]) for n in sys.argv[1:] or FIGS]:
            f.result()
