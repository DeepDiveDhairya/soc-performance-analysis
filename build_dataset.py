"""Flatten the TechAPI JSON files into two CSVs used by the app.

Usage:
    git clone --depth 1 --branch develop https://github.com/GetTechAPI/TechAPI.git
    python build_dataset.py TechAPI/data
"""
import glob
import json
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1] if len(sys.argv) > 1 else "TechAPI/data")
out = Path("data")
out.mkdir(exist_ok=True)

# ---------- SoCs ----------
rows = []
for f in glob.glob(str(root / "soc" / "**" / "*.json"), recursive=True):
    r = json.load(open(f, encoding="utf-8"))
    c = r.get("cpu_config") or {}
    clocks = c.get("clocks_ghz") or []
    rows.append(dict(
        slug=r["slug"], name=r["name"], maker=r["manufacturer"],
        release_date=r["release_date"], nm=r.get("process_nm"),
        clk=max(clocks) if clocks else None, cores=c.get("core_count"),
        arch=c.get("architecture"), gpu=r.get("gpu_name"),
        gcores=r.get("gpu_cores"), gclk=r.get("gpu_clock_mhz"),
        npu=r.get("npu_tops"), modem=r.get("modem"),
        gb_single=r.get("geekbench_single"), gb_multi=r.get("geekbench_multi"),
        antutu=r.get("antutu_score"), verified=r.get("verified"),
    ))
soc = pd.DataFrame(rows)
soc["year"] = pd.to_datetime(soc["release_date"], errors="coerce").dt.year
soc.to_csv(out / "soc_all.csv", index=False)
print("SoCs:", len(soc), "| with AnTuTu:", soc.antutu.notna().sum())

# ---------- OnePlus phones ----------
rows = []
for f in glob.glob(str(root / "smartphone" / "oneplus" / "**" / "*.json"), recursive=True):
    p = json.load(open(f, encoding="utf-8"))
    d = p.get("display") or {}
    rows.append(dict(
        base_model=p.get("base_model_slug"), name=p.get("name"),
        release_date=p.get("release_date"), soc=p.get("soc"),
        ram_gb=p.get("ram_gb"), battery_mah=p.get("battery_mah"),
        weight_g=p.get("weight_g"), screen_inch=d.get("size_inch"),
    ))
op = pd.DataFrame(rows)
op["year"] = pd.to_datetime(op["release_date"], errors="coerce").dt.year
# one row per base model (variants only differ in RAM/storage)
op = op.sort_values("ram_gb", ascending=False).drop_duplicates("base_model")
op.to_csv(out / "oneplus_phones.csv", index=False)
print("OnePlus base models:", len(op))
