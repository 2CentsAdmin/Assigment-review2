"""Portfolio Health agent.

Returns a structured snapshot of the user's portfolio: concentration risk,
performance, benchmark comparison, and 1-3 actionable observations
grounded in the actual holdings. The output dict matches the reference
shape in ASSIGNMENT.md exactly so downstream consumers (HTTP layer, tests)
can index into it without translation.

Design choices defended in README:
  - Pure-Python deterministic math. The `llm` parameter is accepted for
    API consistency with other agents but unused — the math must be
    exact and reproducible, and the test suite runs offline. LLM
    narrative polish can be a stretch later (M7).
  - Position values are normalized to the user's `base_currency` BEFORE
    concentration math, so a multi-currency portfolio (usr_006) is
    weighted correctly.
  - Empty portfolios are not an error — they get a forward-looking BUILD
    response (next steps) rather than a stack trace.
  - Observations are rule-based and capped at 3: highest-severity
    concentration, benchmark delta if available, profile-aware tone
    (income_focus, multi-currency, empty).
"""
from __future__ import annotations

from typing import Any, Iterable

from src.agents.base import DISCLAIMER
from src.market.fx import convert_to_base
from src.market.prices import get_benchmark_return_pct, get_prices

# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------
_CONCENTRATION_HIGH_PCT = 40.0
_CONCENTRATION_WARN_PCT = 25.0
_BENCHMARK_DELTA_NOTABLE = 2.0  # percentage points


# ---------------------------------------------------------------------------
# Math
# ---------------------------------------------------------------------------

def _position_value_in_base(position: dict, base_ccy: str, price: float) -> float:
    native = price * position["quantity"]
    return convert_to_base(native, position.get("currency", base_ccy), base_ccy)


def _compute_position_values(
    positions: list[dict],
    base_ccy: str,
    prices: dict[str, float],
) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for p in positions:
        ticker = p["ticker"]
        price = prices.get(ticker, p["avg_cost"])
        out.append((ticker, _position_value_in_base(p, base_ccy, price)))
    out.sort(key=lambda x: x[1], reverse=True)
    return out


def _concentration(values: list[tuple[str, float]]) -> dict[str, Any]:
    total = sum(v for _, v in values)
    if total <= 0:
        return {
            "top_position": None,
            "top_position_pct": 0.0,
            "top_3_positions_pct": 0.0,
            "flag": "ok",
        }
    top_pct = values[0][1] / total * 100.0
    top_3_pct = sum(v for _, v in values[:3]) / total * 100.0
    if top_pct >= _CONCENTRATION_HIGH_PCT:
        flag = "high"
    elif top_pct >= _CONCENTRATION_WARN_PCT:
        flag = "warning"
    else:
        flag = "ok"
    return {
        "top_position": values[0][0],
        "top_position_pct": round(top_pct, 1),
        "top_3_positions_pct": round(top_3_pct, 1),
        "flag": flag,
    }


def _portfolio_return_pct(
    positions: list[dict],
    base_ccy: str,
    prices: dict[str, float],
) -> float | None:
    """Position-weighted return vs avg_cost. Returns None if all positions
    use their avg_cost as the price (offline mode -> 0% degenerate return)."""
    cost_total = 0.0
    value_total = 0.0
    saw_real_price = False
    for p in positions:
        ticker = p["ticker"]
        avg_cost = p["avg_cost"]
        price = prices.get(ticker, avg_cost)
        if price != avg_cost:
            saw_real_price = True
        ccy = p.get("currency", base_ccy)
        cost_total += convert_to_base(avg_cost * p["quantity"], ccy, base_ccy)
        value_total += convert_to_base(price * p["quantity"], ccy, base_ccy)
    if not saw_real_price or cost_total <= 0:
        return None
    return (value_total / cost_total - 1.0) * 100.0


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------

def _make_observations(
    *,
    user: dict,
    positions: list[dict],
    values: list[tuple[str, float]],
    concentration: dict[str, Any],
    benchmark_label: str,
    portfolio_return_pct: float | None,
    benchmark_return_pct: float | None,
) -> list[dict[str, str]]:
    obs: list[dict[str, str]] = []

    # 1. Concentration is always the most important fact when it's high.
    if concentration["flag"] == "high":
        obs.append({
            "severity": "warning",
            "text": (
                f"{concentration['top_position_pct']}% of your portfolio is in "
                f"{concentration['top_position']} — that's a high single-name concentration. "
                f"A drop in one stock would dominate your returns; consider trimming."
            ),
        })
    elif concentration["flag"] == "warning":
        obs.append({
            "severity": "info",
            "text": (
                f"{concentration['top_position_pct']}% of your portfolio is in "
                f"{concentration['top_position']}. Worth keeping an eye on as it grows."
            ),
        })

    # 2. Benchmark delta (only if we actually fetched real numbers).
    if portfolio_return_pct is not None and benchmark_return_pct is not None:
        delta = portfolio_return_pct - benchmark_return_pct
        if delta >= _BENCHMARK_DELTA_NOTABLE:
            obs.append({
                "severity": "info",
                "text": f"Outperforming {benchmark_label} by {round(delta, 1)}% over the period.",
            })
        elif delta <= -_BENCHMARK_DELTA_NOTABLE:
            obs.append({
                "severity": "info",
                "text": f"Lagging {benchmark_label} by {round(-delta, 1)}% — worth understanding why before adjusting.",
            })

    # 3. Income / dividend tone for income-focused users.
    if user.get("preferences", {}).get("income_focus"):
        obs.append({
            "severity": "info",
            "text": (
                "Allocation is built around dividend income — yield is the focus, "
                "not capital appreciation. Recheck your holdings' dividend coverage annually."
            ),
        })

    # 4. Multi-currency note.
    currencies = {p.get("currency", user.get("base_currency", "USD")) for p in positions}
    if len(currencies) >= 3:
        obs.append({
            "severity": "info",
            "text": (
                f"You hold positions across {len(currencies)} currencies — FX moves "
                f"will affect your reported returns in {user.get('base_currency', 'your base currency')}."
            ),
        })

    return obs[:3]  # cap so the response stays scannable


def _build_empty_portfolio_response(user: dict) -> dict[str, Any]:
    """Empty portfolio -> BUILD-oriented response, never an error."""
    risk = user.get("risk_profile", "moderate")
    benchmark = user.get("preferences", {}).get("preferred_benchmark", "S&P 500")
    return {
        "concentration_risk": {
            "top_position": None,
            "top_position_pct": 0.0,
            "top_3_positions_pct": 0.0,
            "flag": "ok",
        },
        "performance": {
            "total_return_pct": 0.0,
            "annualized_return_pct": 0.0,
        },
        "benchmark_comparison": {
            "benchmark": benchmark,
            "portfolio_return_pct": 0.0,
            "benchmark_return_pct": None,
            "alpha_pct": None,
        },
        "observations": [
            {
                "severity": "info",
                "text": (
                    "Your account is verified and you have no positions yet — you're ready to start. "
                    f"With a {risk} risk profile, consider beginning with a single broad-market ETF "
                    f"(for example one tracking {benchmark}) and a small bond allocation, then add "
                    "positions over time as you settle on your strategy."
                ),
            },
            {
                "severity": "info",
                "text": (
                    "Decide your monthly contribution before picking specific instruments — "
                    "automating a small recurring buy beats waiting for the perfect entry point."
                ),
            },
        ],
        "disclaimer": DISCLAIMER,
    }


# ---------------------------------------------------------------------------
# Public entry
# ---------------------------------------------------------------------------

def run(user: dict, *, llm: Any = None) -> dict[str, Any]:
    """Generate a portfolio health snapshot.

    Args:
        user: portfolio dict (must include `positions`, `base_currency`,
              `preferences.preferred_benchmark`).
        llm: accepted for signature consistency with other agents; unused.

    Returns:
        Flat dict matching the reference shape in ASSIGNMENT.md.
    """
    positions: list[dict] = user.get("positions") or []
    if not positions:
        return _build_empty_portfolio_response(user)

    base_ccy = user.get("base_currency", "USD")
    benchmark_label = user.get("preferences", {}).get("preferred_benchmark", "S&P 500")

    tickers = [p["ticker"] for p in positions]
    avg_cost_fallbacks = {p["ticker"]: p["avg_cost"] for p in positions}
    prices = get_prices(tickers, fallbacks=avg_cost_fallbacks)

    values = _compute_position_values(positions, base_ccy, prices)
    concentration = _concentration(values)
    portfolio_return = _portfolio_return_pct(positions, base_ccy, prices)
    benchmark_return = get_benchmark_return_pct(benchmark_label)

    if portfolio_return is None:
        performance = {"total_return_pct": 0.0, "annualized_return_pct": 0.0}
        portfolio_for_compare = 0.0
    else:
        performance = {
            "total_return_pct": round(portfolio_return, 1),
            "annualized_return_pct": round(portfolio_return, 1),  # period assumed ~1y
        }
        portfolio_for_compare = portfolio_return

    if benchmark_return is None:
        benchmark_comparison = {
            "benchmark": benchmark_label,
            "portfolio_return_pct": round(portfolio_for_compare, 1),
            "benchmark_return_pct": None,
            "alpha_pct": None,
        }
    else:
        benchmark_comparison = {
            "benchmark": benchmark_label,
            "portfolio_return_pct": round(portfolio_for_compare, 1),
            "benchmark_return_pct": round(benchmark_return, 1),
            "alpha_pct": round(portfolio_for_compare - benchmark_return, 1),
        }

    observations = _make_observations(
        user=user,
        positions=positions,
        values=values,
        concentration=concentration,
        benchmark_label=benchmark_label,
        portfolio_return_pct=portfolio_return,
        benchmark_return_pct=benchmark_return,
    )

    if not observations:
        observations = [{
            "severity": "info",
            "text": (
                f"Portfolio looks balanced — no single position dominates and the spread looks "
                f"reasonable for a {user.get('risk_profile', 'moderate')} risk profile."
            ),
        }]

    return {
        "concentration_risk": concentration,
        "performance": performance,
        "benchmark_comparison": benchmark_comparison,
        "observations": observations,
        "disclaimer": DISCLAIMER,
    }
