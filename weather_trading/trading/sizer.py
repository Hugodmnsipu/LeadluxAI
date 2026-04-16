"""Position sizer using fractional Kelly with drawdown protection."""

import logging

from weather_trading.config import (
    BANKROLL_START,
    KELLY_FRACTION,
    MAX_BET_USD,
    MAX_PORTFOLIO_FRAC,
    MIN_BET_USD,
)
from weather_trading.trading.edge import compute_edge

log = logging.getLogger(__name__)


def drawdown_multiplier(bankroll: float, start: float = BANKROLL_START) -> float:
    """Return a scaling factor that reduces bet size during drawdowns.

    Args:
        bankroll: Current bankroll in USD.
        start:    Starting bankroll used to measure drawdown.

    Returns:
        0.5 if drawdown > 7%, 0.75 if > 5%, else 1.0.
    """
    if start <= 0:
        return 1.0
    dd = (start - bankroll) / start
    if dd > 0.07:
        return 0.5
    if dd > 0.05:
        return 0.75
    return 1.0


def kelly_size(
    p_model: float,
    p_market: float,
    bankroll: float,
    fee: float = 0.02,
) -> float:
    """Compute fractional Kelly bet size in USD.

    Applies KELLY_FRACTION (0.25), portfolio cap (15% of bankroll),
    drawdown scaling, and hard min/max limits.

    Args:
        p_model:  Model probability estimate.
        p_market: Market implied probability.
        bankroll: Current bankroll in USD.
        fee:      Taker fee fraction.

    Returns:
        Bet size in USD, in [MIN_BET_USD, MAX_BET_USD].
    """
    edge = compute_edge(p_model, p_market, fee=fee)
    kelly_full = edge["kelly_full"]

    raw = kelly_full * KELLY_FRACTION * bankroll
    capped = min(raw, bankroll * MAX_PORTFOLIO_FRAC)
    scaled = capped * drawdown_multiplier(bankroll)

    size = max(MIN_BET_USD, min(MAX_BET_USD, scaled))
    log.debug(
        "Sizer: kelly_full=%.4f raw=%.2f capped=%.2f size=%.2f",
        kelly_full, raw, capped, size,
    )
    return size
