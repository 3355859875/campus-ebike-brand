"""打一个独立的测速包，拷到别的电脑（例如 i5-14600KF）上一键测速。

  ~/.local/bin/uv run python src/make_bench_kit.py            # → dist/ebike_bench/ 和 dist/ebike_bench.zip

包里有：
  src/        流水线、接口、测速脚本（从 src/ 复制）
  models/     whole（OpenVINO + PyTorch）、whole_int8、final、final_int8（OpenVINO）
  images/     val 的 66 张原图（测速用）
  reference/  本机对每个方案的输出，新机器上逐张比对，确认换了 CPU 结果没变
  pyproject.toml + uv.lock   依赖钉死；Linux 上 torch 走 CPU 版索引，不下 CUDA
  run_bench.bat / run_bench.sh、run_predict.bat / run_predict.sh、README.md
"""

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KIT_SRC = ROOT / "src" / "bench_kit"
OUT = ROOT / "dist" / "ebike_bench"
CODE = ["pipeline.py", "pipeline_whole.py", "brand_vote.py", "predict.py", "sysinfo.py", "bench.py", "bench_steps.py"]
MODELS = {"whole": ["*_openvino_model", "*.pt"], "whole_int8": ["*_openvino_model"],   # 方法二（现在交的）
          "final": ["*_openvino_model"], "final_int8": ["*_openvino_model"]}             # 方法一，对照
SOURCE = {"whole": "v3.0", "whole_int8": "v3.0_int8"}      # 包里的方案名不变，权重用现在交的 v3.0
UV = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")


def copy_models() -> None:
    for name, pats in MODELS.items():
        src, dst = ROOT / "weights" / SOURCE.get(name, name), OUT / "models" / name
        dst.mkdir(parents=True)
        for pat in pats:
            for p in sorted(src.glob(pat)):
                (shutil.copytree if p.is_dir() else shutil.copy2)(p, dst / p.name)
        for extra in ("openvino_导出记录.json", "说明.md"):
            if (src / extra).exists():
                shutil.copy2(src / extra, dst / extra)


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "src").mkdir(parents=True)
    for f in CODE:
        shutil.copy2(ROOT / "src" / f, OUT / "src" / f)
    for f in KIT_SRC.iterdir():
        shutil.copy2(f, OUT / f.name)
    copy_models()
    shutil.copytree(ROOT / "data" / "own" / "images" / "val", OUT / "images")
    # 参考输出：本机用同一份代码和模型跑一遍
    subprocess.run([sys.executable, str(OUT / "src" / "bench.py"), "--save-ref", "--warmup", "1",
                    "--out", str(OUT / "results_参考机")], check=True, cwd=OUT)
    # 锁定依赖（各平台通用的 uv.lock）
    subprocess.run([UV, "lock"], check=True, cwd=OUT)
    for p in OUT.rglob("__pycache__"):
        shutil.rmtree(p)
    z = OUT.with_suffix(".zip")
    z.unlink(missing_ok=True)
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                zf.write(p, Path(OUT.name) / p.relative_to(OUT))
    mb = z.stat().st_size / 1e6
    print(f"→ {OUT.relative_to(ROOT)}/ 和 {z.relative_to(ROOT)}（{mb:.0f} MB）")


if __name__ == "__main__":
    main()
