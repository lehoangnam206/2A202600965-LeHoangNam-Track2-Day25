"""M1 — Efficiency Audit: MFU/MBU, the GPU-Util lie, and idle waste (deck §5).

Run: python missions/m1_efficiency_audit.py
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from collections import defaultdict
from missions._common import load_csv, num, catalog_by_type
from finops import metrics


def _rightsize_recommendations(summary: list[dict], cat: dict,
                               target_mbu: float = 0.60) -> list[dict]:
    """Suggest cheaper GPUs that can still satisfy observed memory bandwidth."""
    options = []
    for gpu_type, c in cat.items():
        hbm = num(c["hbm_gb"])
        options.append({
            "gpu_type": gpu_type,
            "on_demand_hr": num(c["on_demand_hr"]),
            "hbm_gb": hbm,
            "peak_bw_tbs": num(c["peak_bw_tbs"]),
            "usd_per_gb": num(c["on_demand_hr"]) / hbm if hbm else 0.0,
        })

    recs = []
    for s in summary:
        if s["mfu"] >= 0.30 or s["mbu"] >= 0.35:
            continue
        cur = cat[s["gpu_type"]]
        cur_cost = num(cur["on_demand_hr"])
        cur_hbm = num(cur["hbm_gb"])
        observed_bw = s["mbu"] * num(cur["peak_bw_tbs"])
        required_bw = observed_bw / target_mbu if target_mbu else observed_bw
        candidates = [
            o for o in options
            if o["gpu_type"] != s["gpu_type"]
            and o["on_demand_hr"] < cur_cost
            and o["hbm_gb"] >= cur_hbm
            and o["peak_bw_tbs"] >= required_bw * 0.95
        ]
        if not candidates:
            candidates = [
                o for o in options
                if o["gpu_type"] != s["gpu_type"]
                and o["on_demand_hr"] < cur_cost
                and o["peak_bw_tbs"] >= required_bw * 0.95
            ]
        if candidates:
            best = min(candidates, key=lambda o: (o["usd_per_gb"], o["on_demand_hr"]))
            monthly_savings = (cur_cost - best["on_demand_hr"]) * 24 * 30
            recs.append({
                "gpu_id": s["gpu_id"],
                "current_gpu": s["gpu_type"],
                "recommended_gpu": best["gpu_type"],
                "observed_bw_tbs": round(observed_bw, 3),
                "required_peak_bw_tbs": round(required_bw, 3),
                "current_usd_per_gb": round(cur_cost / cur_hbm, 4) if cur_hbm else 0.0,
                "recommended_usd_per_gb": round(best["usd_per_gb"], 4),
                "monthly_savings": round(monthly_savings),
                "savings_pct": round((1.0 - best["on_demand_hr"] / cur_cost) * 100.0, 1),
            })
    return recs


def run(verbose: bool = True) -> dict:
    tel = load_csv("gpu_telemetry.csv")
    cat = catalog_by_type()

    # per-row MFU/MBU, then aggregate per GPU
    agg = defaultdict(lambda: {"util": [], "mfu": [], "mbu": [], "type": None, "idle_hours": 0})
    for r in tel:
        gtype = r["gpu_type"]
        peak_fp16 = num(cat[gtype]["peak_tflops_fp16"])
        peak_bw = num(cat[gtype]["peak_bw_tbs"])
        mfu = metrics.compute_mfu(num(r["achieved_tflops"]), peak_fp16)
        mbu = metrics.compute_mbu(num(r["achieved_bw_tbs"]), peak_bw)
        a = agg[r["gpu_id"]]
        a["type"] = gtype
        a["util"].append(num(r["gpu_util_pct"]))
        a["mfu"].append(mfu)
        a["mbu"].append(mbu)
        if num(r["gpu_util_pct"]) < 10:  # effectively idle this interval (1h)
            a["idle_hours"] += 1

    summary = []
    for gid, a in agg.items():
        summary.append({
            "gpu_id": gid, "gpu_type": a["type"],
            "gpu_util_pct": round(sum(a["util"]) / len(a["util"]), 1),
            "mfu": round(sum(a["mfu"]) / len(a["mfu"]), 3),
            "mbu": round(sum(a["mbu"]) / len(a["mbu"]), 3),
            "idle_hours": a["idle_hours"],
        })

    lies = metrics.flag_util_lies(summary)
    rightsize_recs = _rightsize_recommendations(summary, cat)
    idle_waste = 0.0
    for s in summary:
        on_demand = num(catalog_by_type()[s["gpu_type"]]["on_demand_hr"])
        idle_waste += metrics.idle_waste_usd(s["idle_hours"], on_demand)

    if verbose:
        print("== M1 Efficiency Audit ==")
        print(f"{'GPU':14}{'type':7}{'util%':>7}{'MFU':>7}{'MBU':>7}{'idle_h':>8}")
        for s in sorted(summary, key=lambda x: x["mfu"]):
            print(f"{s['gpu_id']:14}{s['gpu_type']:7}{s['gpu_util_pct']:>7}{s['mfu']:>7}{s['mbu']:>7}{s['idle_hours']:>8}")
        print(f"\nGPU-Util LIES (util>=90% but MFU<30%): {[l['gpu_id'] for l in lies]}")
        print(f"Idle waste (1 day): ${idle_waste:,.2f}  ->  ${idle_waste*30:,.0f}/month")
        if rightsize_recs:
            print("\nMBU-aware right-sizing candidates:")
            print(f"{'GPU':14}{'now':7}{'target':8}{'need BW':>9}{'$/GB now':>10}{'$/GB new':>10}{'save/mo':>10}")
            for r in rightsize_recs:
                print(f"{r['gpu_id']:14}{r['current_gpu']:7}{r['recommended_gpu']:8}"
                      f"{r['required_peak_bw_tbs']:>9.2f}{r['current_usd_per_gb']:>10.3f}"
                      f"{r['recommended_usd_per_gb']:>10.3f}${r['monthly_savings']:>9,}")

    return {"summary": summary, "lies": lies, "idle_waste_daily": round(idle_waste, 2),
            "rightsize_recommendations": rightsize_recs,
            "rightsize_monthly_savings": round(sum(r["monthly_savings"] for r in rightsize_recs))}


if __name__ == "__main__":
    run()
