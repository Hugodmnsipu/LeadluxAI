"""Edge calculation for binary prediction markets."""

import logging

log = logging.getLogger(__name__)


def compute_edge(
    p_model: float,
    p_market: float,
    fee: float = 0.02,
    slippage: float = 0.01,
) -> dict:
    """Compute trading edge metrics for a YES position.

    Args:
        p_model:   Model's estimated probability the event resolves YES.
        p_market:  Current market implied probability (mid price).
        fee:       Taker fee as a fraction (default 2%).
        slippage:  Estimated slippage as a fraction (default 1%).

    Returns:
        Dict with keys: raw_edge, net_ev, kelly_full, is_tradeable.
    """
    if p_market <= 0 or p_market >= 1:
        raise ValueError(f"p_market must be in (0,1), got {p_market}")

    # Decimal odds net of fee
    b = (1.0 / p_market - 1.0) * (1.0 - fee)

    # Full Kelly fraction
    kelly_full = (b * p_model - (1.0 - p_model)) / b if b > 0 else 0.0

    # Net expected value per dollar risked, after fee and slippage.
    # Win: gain (1/p_market - 1)*(1-fee); Lose: lose 1.0 stake.
    net_ev = p_model * (1.0 / p_market - 1.0) * (1.0 - fee) - (1.0 - p_model) - slippage

    raw_edge = p_model - p_market

    from weather_trading.config import MIN_NET_EV, MARKET_PRICE_LO, MARKET_PRICE_HI
    is_tradeable = (
        net_ev > MIN_NET_EV
        and MARKET_PRICE_LO < p_market < MARKET_PRICE_HI
    )

    result = {
        "raw_edge": raw_edge,
        "net_ev": net_ev,
        "kelly_full": kelly_full,
        "is_tradeable": is_tradeable,
    }
    log.debug(
        "Edge: p_model=%.3f p_market=%.3f net_ev=%.4f kelly=%.4f tradeable=%s",
        p_model, p_market, net_ev, kelly_full, is_tradeable,
    )
    return result
