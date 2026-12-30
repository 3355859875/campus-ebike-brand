"""品牌特征标注的后端（模型 B 的数据）。挂在 server.py 上，页面是 /brand。

数据都在 data/own_brand/：
  crops/{train,val}/*.jpg   src/make_crops.py 生成的裁剪图
  裁剪清单.csv               裁剪图来自哪张原图、第几个框
  特征表.json                品牌列表 + 全部特征（ID 永久不变、不复用；停用 / 合并后保留记录）
  标注.json                  每张裁剪图的品牌、特征框（按特征 ID 存，不存 YOLO 类号）、是否已框完
  备份/                      每次改 json 前，距上次备份超过 10 分钟就先备份一份，留最近 100 份
"""

import csv
import json
import os
import re
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
BD = ROOT / "data/own_brand"
FEAT_PATH = BD / "特征表.json"
ANN_PATH = BD / "标注.json"
BACKUP = BD / "备份"
CACHE = ROOT / ".cache" / "品牌缩略图"
STATIC = Path(__file__).resolve().parent / "static"

BRANDS = ["YADEA", "AIMA", "TAILG", "NineBot", "Luyuan", "NIU", "XDAO", "SUNRA", "JINJIAN", "LIMA", "Other", "Unknown"]
NO_FEATURE = {"Unknown"}  # 这些品牌不建特征、不框特征
KINDS = ["车标", "车身字样", "车灯", "造型", "其他"]
CID = re.compile(r"^(ebike|extra)_\d{4}_b\d{1,3}$")
FID = re.compile(r"^([A-Za-z]+)_F(\d{2,3})$")
SIZES = {"thumb": 360}

router = APIRouter()
lock = threading.Lock()
_last_backup: dict[str, float] = {}


# ---------------- 读写 ----------------

def _write_json(path: Path, obj) -> None:
    now = time.time()
    if path.exists() and now - _last_backup.get(path.name, 0) > 600:
        BACKUP.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, BACKUP / f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S}.json")
        _last_backup[path.name] = now
        olds = sorted(BACKUP.glob(f"{path.stem}_*.json"))
        for p in olds[:-100]:
            p.unlink()
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    os.replace(tmp, path)


def _load_crops() -> dict:
    p = BD / "裁剪清单.csv"
    if not p.exists():
        return {}
    out = {}
    for r in csv.DictReader(p.open(encoding="utf-8-sig")):
        out[r["裁剪图"]] = {"split": r["划分"], "src": r["原图"], "box": int(r["框序号"]),
                           "w": int(r["裁剪宽"]), "h": int(r["裁剪高"]),
                           "img": BD / "crops" / r["划分"] / f"{r['裁剪图']}.jpg"}
    return dict(sorted(out.items()))


CROPS = _load_crops()
FT = json.loads(FEAT_PATH.read_text()) if FEAT_PATH.exists() else {"brands": BRANDS, "kinds": KINDS, "features": []}
ANN = json.loads(ANN_PATH.read_text()) if ANN_PATH.exists() else {"crops": {}}


def feat(fid: str) -> dict | None:
    return next((f for f in FT["features"] if f["id"] == fid), None)


def crop_ann(cid: str) -> dict:
    a = ANN["crops"].get(cid, {})
    return {"brand": a.get("brand"), "features": a.get("features", []), "done": a.get("done", False)}


def crop_summary(cid: str) -> dict:
    c, a = CROPS[cid], crop_ann(cid)
    return {"id": cid, "split": c["split"], "src": c["src"], "box": c["box"], "w": c["w"], "h": c["h"], **a}


def feature_list() -> list[dict]:
    """特征表 + 每个特征的数量和样例（最多 12 个，样例 = (裁剪图, 第几个框, 框)）。"""
    stats = {f["id"]: {"train": 0, "val": 0, "examples": []} for f in FT["features"]}
    for cid, a in ANN["crops"].items():
        if cid not in CROPS:
            continue
        for i, fb in enumerate(a.get("features", [])):
            s = stats.get(fb["f"])
            if s is None:
                continue
            s[CROPS[cid]["split"]] += 1
            if len(s["examples"]) < 12:
                s["examples"].append([cid, i, fb["b"]])
    return [{**f, **stats[f["id"]], "count": stats[f["id"]]["train"] + stats[f["id"]]["val"]} for f in FT["features"]]


def get_crop(cid: str) -> dict:
    if not CID.match(cid) or cid not in CROPS:
        raise HTTPException(404, "没有这张裁剪图")
    return CROPS[cid]


def clean_box(b: list[float]) -> list[float] | None:
    if len(b) != 4:
        raise HTTPException(400, "每个框要 4 个数")
    x, y, w, h = b
    x1, y1, x2, y2 = max(0.0, x - w / 2), max(0.0, y - h / 2), min(1.0, x + w / 2), min(1.0, y + h / 2)
    if x2 - x1 <= 0 or y2 - y1 <= 0:
        return None
    return [round((x1 + x2) / 2, 6), round((y1 + y2) / 2, 6), round(x2 - x1, 6), round(y2 - y1, 6)]


def check_features(cid: str, brand: str | None, features: list[dict]) -> list[dict]:
    """特征必须属于这辆车的品牌；停用的特征只允许保留原来就有的框，不能新加。"""
    if features and (brand is None or brand in NO_FEATURE):
        raise HTTPException(400, f"品牌是 {brand or '未定'} 时不能框特征")
    before = {(fb["f"], tuple(fb["b"])) for fb in crop_ann(cid)["features"]}
    out = []
    for fb in features:
        f = feat(fb.get("f", ""))
        if f is None:
            raise HTTPException(400, f"没有特征 {fb.get('f')}")
        if f["brand"] != brand:
            raise HTTPException(400, f"{f['id']} 不属于 {brand}")
        b = clean_box(fb.get("b", []))
        if b is None:
            continue
        if not f["active"] and (f["id"], tuple(b)) not in before:
            raise HTTPException(400, f"{f['id']} 已停用，不能再加新框")
        out.append({"f": f["id"], "b": b})
    return out


# ---------------- 接口 ----------------

class CropBody(BaseModel):
    brand: str | None
    features: list[dict]
    done: bool = False


class AssignBody(BaseModel):
    ids: list[str]
    brand: str | None
    drop: bool = False  # 已框的特征不属于新品牌时，是否删掉


class NewFeature(BaseModel):
    brand: str
    desc: str
    kind: str


class FeaturePatch(BaseModel):
    desc: str | None = None
    kind: str | None = None
    active: bool | None = None


class MergeBody(BaseModel):
    into: str


@router.get("/brand")
def page():
    return FileResponse(STATIC / "brand.html", headers={"Cache-Control": "no-cache"})


@router.get("/api/brand/state")
def state():
    with lock:
        return {"brands": FT["brands"], "noFeature": sorted(NO_FEATURE), "kinds": FT["kinds"],
                "features": feature_list(), "crops": [crop_summary(c) for c in CROPS]}


@router.get("/api/brand/features")
def features():
    with lock:
        return feature_list()


@router.put("/api/brand/crops/{cid}")
def save_crop(cid: str, body: CropBody):
    get_crop(cid)
    with lock:
        if body.brand is not None and body.brand not in FT["brands"]:
            raise HTTPException(400, f"没有品牌 {body.brand}")
        fs = check_features(cid, body.brand, body.features)
        rec = {"brand": body.brand, "features": fs, "done": bool(body.done and body.brand)}
        if rec["brand"] is None and not fs and not rec["done"]:
            ANN["crops"].pop(cid, None)
        else:
            ANN["crops"][cid] = rec
        _write_json(ANN_PATH, ANN)
        return crop_summary(cid)


@router.post("/api/brand/assign")
def assign(body: AssignBody):
    """卡片墙上批量定品牌。品牌变了而且原来框过别的品牌的特征：drop=False 时拒绝，drop=True 时删掉那些框。"""
    for cid in body.ids:
        get_crop(cid)
    with lock:
        if body.brand is not None and body.brand not in FT["brands"]:
            raise HTTPException(400, f"没有品牌 {body.brand}")
        conflict = [c for c in body.ids if crop_ann(c)["brand"] != body.brand and crop_ann(c)["features"]]
        if conflict and not body.drop:
            raise HTTPException(409, json.dumps({"conflict": conflict}, ensure_ascii=False))
        for cid in body.ids:
            a = crop_ann(cid)
            if a["brand"] == body.brand:
                continue
            if body.brand is None:
                ANN["crops"].pop(cid, None)
            else:
                ANN["crops"][cid] = {"brand": body.brand, "features": [], "done": False}
        _write_json(ANN_PATH, ANN)
        return [crop_summary(c) for c in body.ids]


@router.post("/api/brand/features")
def new_feature(body: NewFeature):
    desc = body.desc.strip()
    if body.brand not in FT["brands"] or body.brand in NO_FEATURE:
        raise HTTPException(400, f"{body.brand} 不能建特征")
    if not desc:
        raise HTTPException(400, "说明不能空着：写清楚这个特征是什么，比如「前脸车标，YADEA 字母」")
    if body.kind not in FT["kinds"]:
        raise HTTPException(400, f"类型只能是 {'/'.join(FT['kinds'])}")
    with lock:
        nums = [int(FID.match(f["id"]).group(2)) for f in FT["features"] if f["brand"] == body.brand]
        fid = f"{body.brand}_F{(max(nums) if nums else 0) + 1:02d}"
        FT["features"].append({"id": fid, "brand": body.brand, "desc": desc, "kind": body.kind, "active": True,
                               "merged_into": None, "created": datetime.now().strftime("%Y%m%d")})
        _write_json(FEAT_PATH, FT)
        return feature_list()


@router.patch("/api/brand/features/{fid}")
def patch_feature(fid: str, body: FeaturePatch):
    with lock:
        f = feat(fid)
        if f is None:
            raise HTTPException(404, "没有这个特征")
        if body.desc is not None:
            if not body.desc.strip():
                raise HTTPException(400, "说明不能空着")
            f["desc"] = body.desc.strip()
        if body.kind is not None:
            if body.kind not in FT["kinds"]:
                raise HTTPException(400, "类型不对")
            f["kind"] = body.kind
        if body.active is not None:
            if body.active and f.get("merged_into"):
                raise HTTPException(400, f"已经合并进 {f['merged_into']}，不能再启用")
            f["active"] = body.active
        _write_json(FEAT_PATH, FT)
        return feature_list()


@router.post("/api/brand/features/{fid}/merge")
def merge_feature(fid: str, body: MergeBody):
    """把 fid 的框全部改归 into，fid 停用并记下合并去向。"""
    with lock:
        a, b = feat(fid), feat(body.into)
        if a is None or b is None:
            raise HTTPException(404, "没有这个特征")
        if a["id"] == b["id"] or a["brand"] != b["brand"]:
            raise HTTPException(400, "只能合并到同一品牌的另一个特征")
        if not b["active"]:
            raise HTTPException(400, f"{b['id']} 已停用，先启用再合并")
        moved = 0
        for rec in ANN["crops"].values():
            for fb in rec.get("features", []):
                if fb["f"] == a["id"]:
                    fb["f"] = b["id"]
                    moved += 1
        a["active"], a["merged_into"] = False, b["id"]
        _write_json(ANN_PATH, ANN)
        _write_json(FEAT_PATH, FT)
        return {"moved": moved, "features": feature_list()}


def _thumb(src: Path, out: Path, box: tuple | None, size: int) -> Path:
    if not out.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as im:
            im = im.convert("RGB")
            if box:
                im = im.crop(box)
            im.thumbnail((size, size), Image.LANCZOS)
            tmp = out.with_suffix(".tmp.jpg")
            im.save(tmp, quality=85)
            tmp.replace(out)
    return out


@router.get("/crop/{cid}.jpg")
def crop_image(cid: str, s: str = "view"):
    c = get_crop(cid)
    if s not in SIZES or max(c["w"], c["h"]) <= SIZES[s]:
        return FileResponse(c["img"])
    out = CACHE / f"{cid}_{c['img'].stat().st_mtime_ns}_{s}.jpg"
    return FileResponse(_thumb(c["img"], out, None, SIZES[s]), headers={"Cache-Control": "max-age=86400"})


@router.get("/api/brand/featimg/{cid}/{i}.jpg")
def feature_image(cid: str, i: int):
    """某张裁剪图里第 i 个特征框的小图（四周多带一点），特征表和标注面板里当样例用。"""
    c = get_crop(cid)
    with lock:
        fs = crop_ann(cid)["features"]
        if not 0 <= i < len(fs):
            raise HTTPException(404, "没有这个框")
        x, y, w, h = fs[i]["b"]
    m = 0.15
    box = (max(0, round((x - w / 2 - m * w) * c["w"])), max(0, round((y - h / 2 - m * h) * c["h"])),
           min(c["w"], round((x + w / 2 + m * w) * c["w"])), min(c["h"], round((y + h / 2 + m * h) * c["h"])))
    if box[2] <= box[0] or box[3] <= box[1]:
        raise HTTPException(404, "框太小")
    out = CACHE / f"f_{cid}_{'_'.join(map(str, box))}.jpg"
    return FileResponse(_thumb(c["img"], out, box, 160), headers={"Cache-Control": "max-age=86400"})
