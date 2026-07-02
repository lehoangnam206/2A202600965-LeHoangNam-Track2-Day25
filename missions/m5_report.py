"""M5 — Optimization Report: combine M1-M4 into baseline-vs-optimized (deck §1/§11).

Run: python missions/m5_report.py   ->  outputs/report.md + outputs/savings.png
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import os
from missions._common import num, catalog_by_type, ROOT
from finops import report, sustainability
from missions import m1_efficiency_audit, m2_inference_levers, m3_purchasing

DAYS = 30
# one tier down for over-provisioned ("util-lie") GPUs
RIGHTSIZE_MAP = {"H100": "A100", "H200": "H100", "A100": "A10G", "A10G": "L4", "L4": "L4"}


def run(verbose: bool = True) -> dict:
    r1 = m1_efficiency_audit.run(verbose=False)
    r2 = m2_inference_levers.run(verbose=False)
    r3 = m3_purchasing.run(verbose=False)
    cat = catalog_by_type()

    # --- buckets ---
    infer_savings = (r2["baseline_daily"] - r2["optimized_daily"]) * DAYS
    purchasing_savings = r3["on_demand_monthly"] - r3["optimized_monthly"]

    idle_savings = r1["idle_waste_daily"] * DAYS
    rightsize_savings = 0.0
    for lie in r1["lies"]:
        cur = lie["gpu_type"]
        tgt = RIGHTSIZE_MAP.get(cur, cur)
        delta = num(cat[cur]["on_demand_hr"]) - num(cat[tgt]["on_demand_hr"])
        rightsize_savings += max(0.0, delta) * 24 * DAYS

    levers = {
        "Inference (cascade/cache/batch)": round(infer_savings),
        "Purchasing (spot/reserved)": round(purchasing_savings),
        "Right-size util-lies": round(rightsize_savings),
        "Kill idle GPUs": round(idle_savings),
    }
    baseline = r2["baseline_daily"] * DAYS + r3["on_demand_monthly"]
    optimized = baseline - sum(levers.values())
    total_pct = sum(levers.values()) / baseline * 100 if baseline else 0.0

    # --- sustainability snapshot ---
    median_tokens = 800
    wh = sustainability.wh_per_query(median_tokens)
    carbon = r3["carbon_schedule"]
    sust = {
        "wh_per_query": wh,
        "carbon_g": sustainability.carbon_g(wh, "us-east-1"),
        "cleanest_region": carbon["cleanest_region"],
        "best_region": carbon["balanced_region"],
    }

    reasoning = r2["reasoning_budget"]
    cache_small = r2["cache_economics"]["small"]
    cache_large = r2["cache_economics"]["large"]
    rightsize = r1["rightsize_recommendations"]
    extension_notes = [
        f"- **Cache economics:** observed cache reads average {cache_small['avg_cache_reads']:.2f} per prefix; "
        f"break-even is {cache_small['break_even_reads']:.2f} reads, so cache is worth it for small={cache_small['worth_it']} "
        f"and large={cache_large['worth_it']}.",
        f"- **Reasoning budget:** reasoning is {reasoning['reasoning_traffic_share_pct']:.1f}% of tokens but "
        f"{reasoning['reasoning_cost_share_pct']:.1f}% of optimized inference cost and "
        f"{reasoning['reasoning_wh_share_pct']:.1f}% of query energy. Capping reasoning to 10% of tokens saves about "
        f"${reasoning['cap_to_10pct_savings_daily']:.2f}/day and {reasoning['cap_to_10pct_wh_saved_daily']:.0f} Wh/day.",
        f"- **MBU right-sizing:** {len(rightsize)} memory-bound GPU(s) have cheaper bandwidth-safe targets, worth "
        f"about ${r1['rightsize_monthly_savings']:,.0f}/month before migration risk.",
        f"- **Tier policy:** interruption/duration-aware purchasing changes simple-policy savings from "
        f"{r3['simple_policy_savings_pct']:.1f}% to {r3['savings_pct']:.1f}%.",
        f"- **Carbon-aware scheduling:** moving interruptible jobs from us-east-1 to {carbon['cleanest_region']} saves "
        f"{carbon['carbon_saved_g']:,} gCO2e ({carbon['carbon_saved_pct']:.1f}%). Balanced region for cost+carbon is "
        f"{carbon['balanced_region']}; use it when latency is not user-facing.",
    ]

    md = report.build_report(baseline, optimized, levers, sustainability=sust,
                             extension_notes=extension_notes)
    out_md = os.path.join(ROOT, "outputs", "report.md")
    os.makedirs(os.path.dirname(out_md), exist_ok=True)
    with open(out_md, "w") as f:
        f.write(md)
    writeup_path = os.path.join(ROOT, "outputs", "writeup.md")
    with open(writeup_path, "w") as f:
        f.write(_build_writeup(baseline, optimized, levers, r1, r2, r3, sust))
    png = report.savings_waterfall(levers, os.path.join(ROOT, "outputs", "savings.png"))

    if verbose:
        print("== M5 Optimization Report ==")
        print(md)
        print(f"\nWritten: outputs/report.md" + (f" + outputs/savings.png" if png else " (matplotlib absent: PNG skipped)"))

    return {"baseline_monthly": round(baseline), "optimized_monthly": round(optimized),
            "levers": levers, "total_savings_pct": round(total_pct, 1),
            "writeup": writeup_path}


def _build_writeup(baseline: float, optimized: float, levers: dict, r1: dict, r2: dict,
                   r3: dict, sust: dict) -> str:
    savings = baseline - optimized
    pct = savings / baseline * 100 if baseline else 0.0
    top_lever = max(levers.items(), key=lambda kv: kv[1])
    reasoning = r2["reasoning_budget"]
    carbon = r3["carbon_schedule"]
    lie_ids = ", ".join(l["gpu_id"] for l in r1["lies"])
    lines = [
        "# Short FinOps Write-up",
        "",
        f"Baseline monthly spend is ${baseline:,.0f}; optimized spend is ${optimized:,.0f}, "
        f"for ${savings:,.0f} saved ({pct:.1f}%). Inference unit cost drops from "
        f"${r2['baseline_per_m']:.3f}/1M-token to ${r2['optimized_per_m']:.3f}/1M-token.",
        "",
        f"The largest lever is **{top_lever[0]}** at ${top_lever[1]:,.0f}/month. "
        "It should be prioritized first because it improves the numerator and denominator: "
        "lower model price, cache discount, batch discount, and better token throughput.",
        "",
        f"GPU-Util lies appear on {lie_ids}. These GPUs look busy, but MFU is low, so clock activity "
        "does not translate into rented FLOPs. MBU-aware right-sizing proposes cheaper targets for "
        f"{len(r1['rightsize_recommendations'])} GPU(s), worth about ${r1['rightsize_monthly_savings']:,.0f}/month.",
        "",
        f"Reasoning traffic is {reasoning['reasoning_traffic_share_pct']:.1f}% of tokens but "
        f"{reasoning['reasoning_wh_share_pct']:.1f}% of Wh. The routing rule is to reserve reasoning "
        "for low-confidence or multi-step requests and cap it near 10% of token volume.",
        "",
        f"For sustainability, deploy flexible training/eval jobs in {carbon['cleanest_region']} when latency allows; "
        f"that saves {carbon['carbon_saved_g']:,} gCO2e versus us-east-1. The balanced cost+carbon region is "
        f"{sust['best_region']}.",
        "",
        "First actions for NimbusAI: enforce request routing and cache policy, move interruptible jobs to spot, "
        "turn off idle GPUs, and require team/project tags before chargeback.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    run()
