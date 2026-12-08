"""模型 B 的检测结果 → 这辆车的品牌（20261208 定的汇总规则）。

1. 置信度低于 CONF_MIN 的特征不算。
2. 同一个特征（同一个类）在一辆车上检出多次，只取最高的置信度，只算一次。
   否则特征建得多的品牌、或者重复检出的特征会占便宜。
3. 按品牌把各特征的分数加起来，最高的就是品牌。
4. 一个特征都没有 → Unknown。
5. 输出置信度 = 模型 A 的框置信度 × 最高品牌分数占所有品牌分数之和的比例（mAP 按它排序）。

类名是特征 ID，比如 YADEA_F01，品牌就是「_F」前面的部分。
"""

CONF_MIN = 0.25
UNKNOWN = "Unknown"


def brand_of(feature_id: str) -> str:
    return feature_id.rsplit("_F", 1)[0]


def vote(names: list[str], scores: list[float], det_conf: float = 1.0, conf_min: float = CONF_MIN) -> dict:
    """names / scores：模型 B 在这辆车的裁剪图上检出的每个框的类名和置信度。"""
    best: dict[str, float] = {}
    for n, s in zip(names, scores):
        if s >= conf_min and s > best.get(n, 0.0):
            best[n] = s
    per_brand: dict[str, float] = {}
    for n, s in best.items():
        b = brand_of(n)
        per_brand[b] = per_brand.get(b, 0.0) + s
    if not per_brand:
        return {"brand": UNKNOWN, "conf": det_conf, "scores": {}}
    brand = max(per_brand, key=per_brand.get)
    share = per_brand[brand] / sum(per_brand.values())
    return {"brand": brand, "conf": det_conf * share, "scores": per_brand}


if __name__ == "__main__":  # 简单自测
    r = vote(["YADEA_F01", "YADEA_F01", "YADEA_F01", "AIMA_F01", "AIMA_F02", "NIU_F03"],
             [0.30, 0.35, 0.32, 0.40, 0.30, 0.10], det_conf=0.9)
    # YADEA 重复 3 次只算 0.35；AIMA 0.40 + 0.30 = 0.70；NIU 低于阈值不算
    assert r["brand"] == "AIMA" and abs(r["scores"]["YADEA"] - 0.35) < 1e-9 and "NIU" not in r["scores"], r
    assert abs(r["conf"] - 0.9 * 0.70 / 1.05) < 1e-9
    assert vote([], [], 0.8) == {"brand": "Unknown", "conf": 0.8, "scores": {}}
    assert brand_of("NineBot_F12") == "NineBot"
    print("自测通过：", r)
