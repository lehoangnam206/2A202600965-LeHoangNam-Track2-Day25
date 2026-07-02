"""M3 — Purchasing Strategy: break-even, tier choice, spot-checkpoint sim (deck §4).

Run: python missions/m3_purchasing.py
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from missions._common import load_csv, num, catalog_by_type
from finops import pricing, sustainability

DAYS = 30


def _carbon_aware_schedule(jobs: list[dict], cat: dict) -> dict:
    regions = sorted(sustainability.REGION_CARBON)
    cleanest = min(regions, key=lambda r: sustainability.REGION_CARBON[r])
    cheapest = min(regions, key=lambda r: sustainability.REGION_PRICE_KWH[r])
    balanced = min(
        regions,
        key=lambda r: (
            sustainability.REGION_CARBON[r] / max(sustainability.REGION_CARBON.values())
            + sustainability.REGION_PRICE_KWH[r] / max(sustainability.REGION_PRICE_KWH.values())
        ),
    )
    rows = []
    total_base_carbon = total_best_carbon = 0.0
    total_base_energy_cost = total_best_energy_cost = 0.0
    for j in jobs:
        if not bool(int(num(j["interruptible"]))):
            continue
        gtype = j["gpu_type"]
        wh = num(cat[gtype]["watts"]) * int(num(j["num_gpus"])) * num(j["hours_per_day"]) * num(j["days"])
        base_carbon = sustainability.carbon_g(wh, "us-east-1")
        best_carbon = sustainability.carbon_g(wh, cleanest)
        base_energy_cost = sustainability.energy_cost_usd(wh, "us-east-1")
        best_energy_cost = sustainability.energy_cost_usd(wh, balanced)
        total_base_carbon += base_carbon
        total_best_carbon += best_carbon
        total_base_energy_cost += base_energy_cost
        total_best_energy_cost += best_energy_cost
        rows.append({
            "job_id": j["job_id"],
            "gpu_type": gtype,
            "kwh": round(wh / 1000.0, 2),
            "base_region": "us-east-1",
            "clean_region": cleanest,
            "balanced_region": balanced,
            "base_carbon_g": round(base_carbon),
            "clean_carbon_g": round(best_carbon),
            "carbon_saved_g": round(base_carbon - best_carbon),
        })

    by_region = []
    total_wh = sum(
        num(cat[j["gpu_type"]]["watts"]) * int(num(j["num_gpus"])) * num(j["hours_per_day"]) * num(j["days"])
        for j in jobs if bool(int(num(j["interruptible"])))
    )
    for region in regions:
        by_region.append({
            "region": region,
            "usd_per_kwh": sustainability.REGION_PRICE_KWH[region],
            "gco2_per_kwh": sustainability.REGION_CARBON[region],
            "energy_cost_usd": round(sustainability.energy_cost_usd(total_wh, region), 2),
            "carbon_g": round(sustainability.carbon_g(total_wh, region)),
        })

    return {
        "jobs": rows,
        "by_region": by_region,
        "cleanest_region": cleanest,
        "cheapest_region": cheapest,
        "balanced_region": balanced,
        "carbon_saved_g": round(total_base_carbon - total_best_carbon),
        "carbon_saved_pct": round((1.0 - total_best_carbon / total_base_carbon) * 100.0, 1) if total_base_carbon else 0.0,
        "energy_cost_delta_usd": round(total_best_energy_cost - total_base_energy_cost, 2),
        "latency_note": "Cleanest regions can be farther from users; use them first for interruptible training/eval.",
    }


def run(verbose: bool = True) -> dict:
    jobs = load_csv("workloads.csv")
    cat = catalog_by_type()
    on_demand_monthly = optimized_monthly = 0.0
    simple_monthly = 0.0
    recs = []
    for j in jobs:
        gtype = j["gpu_type"]
        ngpu = int(num(j["num_gpus"]))
        hpd = num(j["hours_per_day"])
        interruptible = bool(int(num(j["interruptible"])))
        planning_days = 365 if not interruptible and j.get("kind") == "infer" else num(j["days"])
        c = cat[gtype]
        gpu_hours = hpd * DAYS * ngpu
        od = num(c["on_demand_hr"])
        on_demand_cost = gpu_hours * od

        simple_tier = pricing.simple_recommend_tier(hpd, interruptible)
        tier = pricing.recommend_tier(hpd, interruptible, gpu_type=gtype, job_days=planning_days)

        simple_monthly += _tier_cost(simple_tier, gpu_hours, c, od)
        if tier == "spot":
            sim = pricing.spot_checkpoint_cost(
                gpu_hours, num(c["spot_hr"]), od,
                interrupt_rate=pricing.GPU_SPOT_INTERRUPT_RATES.get(gtype, 0.06),
            )
            opt_cost = sim["spot_cost"]
        elif tier == "reserved":
            commitment = "1yr" if planning_days < 180 else "3yr"
            price_key = "reserved_1yr_hr" if commitment == "1yr" else "reserved_3yr_hr"
            opt_cost = gpu_hours * num(c[price_key])
        else:
            commitment = ""
            opt_cost = on_demand_cost

        on_demand_monthly += on_demand_cost
        optimized_monthly += opt_cost
        recs.append({"job_id": j["job_id"], "gpu_type": gtype, "tier": tier,
                     "commitment": commitment if tier == "reserved" else "",
                     "simple_tier": simple_tier,
                     "on_demand": round(on_demand_cost), "optimized": round(opt_cost)})

    savings = on_demand_monthly - optimized_monthly
    savings_pct = savings / on_demand_monthly * 100 if on_demand_monthly else 0.0
    simple_savings_pct = (on_demand_monthly - simple_monthly) / on_demand_monthly * 100 if on_demand_monthly else 0.0
    carbon = _carbon_aware_schedule(jobs, cat)

    if verbose:
        print("== M3 Purchasing Strategy ==")
        print(f"break-even utilization @ 45% reserved discount = {pricing.break_even_utilization(0.45):.0%}")
        print(f"{'job':18}{'gpu':7}{'tier':11}{'commit':8}{'on-demand':>12}{'optimized':>12}")
        for r in recs:
            print(f"{r['job_id']:18}{r['gpu_type']:7}{r['tier']:11}{r['commitment']:8}"
                  f"${r['on_demand']:>11,}${r['optimized']:>11,}")
        print(f"\nmonthly: on-demand ${on_demand_monthly:,.0f} -> optimized ${optimized_monthly:,.0f}  ({savings_pct:.1f}% saved)")
        print(f"policy comparison: simple={simple_savings_pct:.1f}% saved -> extended={savings_pct:.1f}% saved")
        print("\nCarbon-aware scheduling for interruptible jobs:")
        print(f"  cleanest={carbon['cleanest_region']} cheapest={carbon['cheapest_region']} balanced={carbon['balanced_region']}")
        print(f"  carbon saved vs us-east-1: {carbon['carbon_saved_g']:,} gCO2e ({carbon['carbon_saved_pct']:.1f}%)")

    return {"recommendations": recs, "on_demand_monthly": round(on_demand_monthly),
            "optimized_monthly": round(optimized_monthly), "savings_pct": round(savings_pct, 1),
            "simple_policy_savings_pct": round(simple_savings_pct, 1), "carbon_schedule": carbon}


def _tier_cost(tier: str, gpu_hours: float, catalog_row: dict, on_demand_hr: float) -> float:
    if tier == "spot":
        return pricing.spot_checkpoint_cost(gpu_hours, num(catalog_row["spot_hr"]), on_demand_hr)["spot_cost"]
    if tier == "reserved":
        return gpu_hours * num(catalog_row["reserved_3yr_hr"])
    return gpu_hours * on_demand_hr


if __name__ == "__main__":
    run()
