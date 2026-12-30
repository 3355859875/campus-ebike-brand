"""本机信息：CPU 型号、核数、内存、系统、关键库版本。测速和 Demo 都用它，Windows / Linux / macOS 都能取到 CPU 型号。
hardware() 再多读一层会影响速度的配置（主频、内存条、电源计划、显卡、当前占用），读不到的就不写。"""

import base64
import json
import os
import platform
import subprocess
import sys


def cpu_name() -> str:
    try:
        if sys.platform == "win32":
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  timeout=5).stdout.strip()
        with open("/proc/cpuinfo") as f:
            for ln in f:
                if ln.startswith("model name"):
                    return ln.split(":", 1)[1].strip()
        # ARM 的 Linux（如鲲鹏）/proc/cpuinfo 里没有 model name，lscpu 能查出来
        for ln in subprocess.run(["lscpu"], capture_output=True, text=True, timeout=5).stdout.splitlines():
            if ln.startswith("Model name:"):
                return ln.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def mem_gb() -> float | None:
    try:
        if sys.platform == "win32":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return round(m.ullTotalPhys / 2**30, 1)
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except Exception:
        return None


WIN = r"""
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$ErrorActionPreference = 'SilentlyContinue'
$c = @(Get-CimInstance Win32_Processor)[0]
$r = [ordered]@{}
$r['物理核数'] = $c.NumberOfCores
$r['标称主频_MHz'] = $c.MaxClockSpeed
$r['测速前CPU占用_%'] = $c.LoadPercentage
$r['内存条'] = (@(Get-CimInstance Win32_PhysicalMemory) | ForEach-Object { "$([math]::Round($_.Capacity/1GB)) GB @ $($_.ConfiguredClockSpeed) MT/s" }) -join ' + '
$r['主板'] = (Get-CimInstance Win32_BaseBoard).Product
$r['显卡'] = (@(Get-CimInstance Win32_VideoController) | ForEach-Object { $_.Name }) -join ' + '
$r['电源计划'] = ((powercfg /getactivescheme) -replace '^.*\((.*)\).*$', '$1') -join ''
$b = Get-CimInstance Win32_Battery
if ($b) { $r['供电'] = $(if (@($b)[0].BatteryStatus -eq 1) { '电池' } else { '插电' }) }
$r | ConvertTo-Json
"""


def hardware() -> dict:
    """每次现读，不用缓存：同一台电脑换了内存条、电源计划，结果也会变。"""
    def run(*cmd, **kw):
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=40, **kw).stdout

    out = {}
    try:
        if sys.platform == "win32":
            enc = base64.b64encode(WIN.encode("utf-16-le")).decode()  # 避开引号和中文的转义问题
            out = json.loads(run("powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", enc).lstrip("\ufeff"))
        elif sys.platform == "darwin":
            v = run("sysctl", "-n", "hw.physicalcpu", "hw.perflevel0.physicalcpu", "hw.perflevel1.physicalcpu", "hw.model").split()
            out = {"物理核数": int(v[0]), "性能核 / 能效核": f"{v[1]} / {v[2]}", "机型": v[3], "测速前 1 分钟负载": round(os.getloadavg()[0], 1)}
        else:
            for ln in run("lscpu", env={**os.environ, "LC_ALL": "C"}).splitlines():
                k, _, v = ln.partition(":")
                if k in ("Socket(s)", "Core(s) per socket", "CPU max MHz"):
                    out[k] = v.strip()
            out["测速前 1 分钟负载"] = round(os.getloadavg()[0], 1)
    except Exception as e:
        out["没读全"] = f"{type(e).__name__}: {e}"[:120]
    return {k: v for k, v in out.items() if v not in (None, "")}


def info() -> dict:
    out = {"CPU": cpu_name(), "逻辑核数": os.cpu_count(), "内存_GB": mem_gb(),
           "系统": platform.platform(), "Python": platform.python_version()}
    for mod in ("torch", "ultralytics", "openvino", "numpy"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    return out


if __name__ == "__main__":
    print(json.dumps(info() | {"硬件": hardware()}, ensure_ascii=False, indent=1))
