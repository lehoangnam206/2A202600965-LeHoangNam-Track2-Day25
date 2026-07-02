"""M2 — Inference Cost Levers: $/1M-token, batch x cache x cascade (deck §7).

Run: python missions/m2_inference_levers.py
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from missions._common import load_csv, num
from finops import pricing, sustainability

# $/1M tokens (input, output) — illustrative 2026.
MODEL_PRICES = {"small": (0.20, 0.40), "large": (3.00, 15.00)}
REASONING_COST_MULTIPLIER = 4.0


def _cache_economics(rows: list[dict]) -> dict:
    cached_rows = [r for r in rows if int(num(r["cached_input_tokens"])) > 0]
    prefixes = {(r.get("project", ""), r.get("route_tier", "")) for r in cached_rows}
    avg_reads = len(cached_rows) / max(1, len(prefixes))
    by_tier = {}
    for tier, (price_in, _) in MODEL_PRICES.items():
        write_cost = price_in / price_in if price_in else 0.0
        threshold = pricing.cache_break_even_reads(write_cost, read_discount=0.10)
        by_tier[tier] = {
            "avg_cache_reads": round(avg_reads, 2),
            "break_even_reads": round(threshold, 2),
            "worth_it": pricing.cache_is_worth_it(avg_reads, write_cost, read_discount=0.10),
        }
    return by_tier


def _reasoning_budget(rows: list[dict]) -> dict:
    groups = {
        "reasoning": {"cost": 0.0, "tokens": 0, "requests": 0, "wh": 0.0},
        "standard": {"cost": 0.0, "tokens": 0, "requests": 0, "wh": 0.0},
    }
    for r in rows:
        inp, out = int(num(r["input_tokens"])), int(num(r["output_tokens"]))
        tokens = inp + out
        is_reasoning = bool(int(num(r["is_reasoning"])))
        key = "reasoning" if is_reasoning else "standard"
        pin, pout = MODEL_PRICES[r["route_tier"]]
        cost = pricing.request_cost(inp, out, pin, pout,
                                    cached_in=int(num(r["cached_input_tokens"])),
                                    batch=bool(int(num(r["is_batch"]))))
        if is_reasoning:
            cost *= REASONING_COST_MULTIPLIER
        groups[key]["cost"] += cost
        groups[key]["tokens"] += tokens
        groups[key]["requests"] += 1
        groups[key]["wh"] += sustainability.wh_per_query(tokens, is_reasoning=is_reasoning)

    total_cost = groups["reasoning"]["cost"] + groups["standard"]["cost"]
    total_tokens = groups["reasoning"]["tokens"] + groups["standard"]["tokens"]
    total_requests = groups["reasoning"]["requests"] + groups["standard"]["requests"]
    total_wh = groups["reasoning"]["wh"] + groups["standard"]["wh"]
    reasoning = groups["reasoning"]
    standard = groups["standard"]
    standard_cost_per_token = standard["cost"] / max(1, standard["tokens"])
    standard_wh_per_token = standard["wh"] / max(1, standard["tokens"])
    cap_tokens = total_tokens * 0.10
    excess_tokens = max(0.0, reasoning["tokens"] - cap_tokens)
    reasoning_cost_per_token = reasoning["cost"] / max(1, reasoning["tokens"])
    reasoning_wh_per_token = reasoning["wh"] / max(1, reasoning["tokens"])
    return {
        "reasoning_cost_daily": round(reasoning["cost"], 2),
        "standard_cost_daily": round(standard["cost"], 2),
        "reasoning_cost_share_pct": round(reasoning["cost"] / total_cost * 100.0, 1) if total_cost else 0.0,
        "reasoning_traffic_share_pct": round(reasoning["tokens"] / total_tokens * 100.0, 1) if total_tokens else 0.0,
        "reasoning_request_share_pct": round(reasoning["requests"] / total_requests * 100.0, 1) if total_requests else 0.0,
        "reasoning_wh_daily": round(reasoning["wh"], 2),
        "standard_wh_daily": round(standard["wh"], 2),
        "reasoning_wh_share_pct": round(reasoning["wh"] / total_wh * 100.0, 1) if total_wh else 0.0,
        "cap_to_10pct_savings_daily": round(excess_tokens * max(0.0, reasoning_cost_per_token - standard_cost_per_token), 2),
        "cap_to_10pct_wh_saved_daily": round(excess_tokens * max(0.0, reasoning_wh_per_token - standard_wh_per_token), 2),
        "routing_rule": "Require reasoning only for low-confidence or multi-step tasks; route the rest to small/non-reasoning.",
    }


def run(verbose: bool = True) -> dict:
    rows = load_csv("token_usage.csv")
    cache_economics = _cache_economics(rows)
    cache_allowed = {tier: info["worth_it"] for tier, info in cache_economics.items()}
    base_cost = opt_cost = 0.0
    total_tokens = 0
    for r in rows:
        inp, out = int(num(r["input_tokens"])), int(num(r["output_tokens"]))
        cached = int(num(r["cached_input_tokens"]))
        is_batch = bool(int(num(r["is_batch"])))
        total_tokens += inp + out
        # BASELINE: naive deployment — everything on the large model, no cache, no batch
        lin, lout = MODEL_PRICES["large"]
        base_cost += pricing.request_cost(inp, out, lin, lout)
        # OPTIMIZED: cascade (route_tier), prompt caching, batch API
        pin, pout = MODEL_PRICES[r["route_tier"]]
        cached = cached if cache_allowed.get(r["route_tier"], True) else 0
        opt_cost += pricing.request_cost(inp, out, pin, pout, cached_in=cached, batch=is_batch)

    base_pm = pricing.dollars_per_million(base_cost, total_tokens)
    opt_pm = pricing.dollars_per_million(opt_cost, total_tokens)
    savings_pct = (1 - opt_cost / base_cost) * 100 if base_cost else 0.0
    reasoning = _reasoning_budget(rows)

    if verbose:
        print("== M2 Inference Cost Levers ==")
        print(f"requests={len(rows)}  tokens={total_tokens:,}")
        print(f"baseline  : ${base_cost:,.2f}/day   ${base_pm:.3f}/1M-token")
        print(f"optimized : ${opt_cost:,.2f}/day   ${opt_pm:.3f}/1M-token")
        print(f"savings   : {savings_pct:.1f}%  (cascade + caching + batch)")
        print(f"discount stack (batch + 100% cache): {pricing.discount_stack(batch=True, cache_hit_frac=1.0):.3f} of naive")
        print("\nCache economics:")
        for tier, info in cache_economics.items():
            print(f"  {tier:5} avg_reads={info['avg_cache_reads']:.2f} "
                  f"break_even={info['break_even_reads']:.2f} worth_it={info['worth_it']}")
        print("\nReasoning budget:")
        print(f"  reasoning traffic={reasoning['reasoning_traffic_share_pct']:.1f}% tokens, "
              f"cost={reasoning['reasoning_cost_share_pct']:.1f}% of $, "
              f"energy={reasoning['reasoning_wh_share_pct']:.1f}% of Wh")
        print(f"  cap to 10% tokens saves ${reasoning['cap_to_10pct_savings_daily']:.2f}/day "
              f"and {reasoning['cap_to_10pct_wh_saved_daily']:.1f} Wh/day")

    return {
        "baseline_daily": round(base_cost, 2), "optimized_daily": round(opt_cost, 2),
        "baseline_per_m": round(base_pm, 3), "optimized_per_m": round(opt_pm, 3),
        "savings_pct": round(savings_pct, 1), "total_tokens": total_tokens,
        "cache_economics": cache_economics, "reasoning_budget": reasoning,
    }


if __name__ == "__main__":
    run()
