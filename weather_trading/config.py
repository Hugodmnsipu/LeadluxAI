"""Central configuration for the weather trading system."""

CITIES = [
    {"name": "New York",    "lat": 40.7128, "lon": -74.0060, "timezone": "America/New_York"},
    {"name": "Miami",       "lat": 25.7617, "lon": -80.1918, "timezone": "America/New_York"},
    {"name": "Chicago",     "lat": 41.8781, "lon": -87.6298, "timezone": "America/Chicago"},
    {"name": "Los Angeles", "lat": 34.0522, "lon": -118.2437, "timezone": "America/Los_Angeles"},
]

MODELS = ["gfs", "ecmwf_ifs025", "icon_global", "gem_global"]

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

GAMMA_API_URL = "https://gamma-api.polymarket.com/markets"

TEMPERATURE_KEYWORDS = [
    "temperature", "degrees", "celsius", "fahrenheit", "high temp", "low temp"
]

# Risk parameters
BANKROLL_START = 100.0          # USD, paper trading
KELLY_FRACTION  = 0.25
MIN_BET_USD     = 3.0
MAX_BET_USD     = 15.0
MAX_PORTFOLIO_FRAC = 0.15       # max 15% of bankroll per trade
MIN_NET_EV      = 0.04          # minimum edge to trade
MARKET_PRICE_LO = 0.10          # skip near-certain outcomes
MARKET_PRICE_HI = 0.90
FEE             = 0.02
SLIPPAGE        = 0.01
DAILY_LOSS_LIMIT_FRAC = 0.10    # circuit breaker at 10% daily loss

# Scheduler
SCHEDULER_INTERVAL_MINUTES = 60

DB_PATH = "weather_trading.db"
