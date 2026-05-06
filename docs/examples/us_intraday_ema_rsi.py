# ============================================================
# US stock intraday EMA + RSI strategy
# ============================================================
#
# Intended setup:
# - market_category: USStock
# - broker: IBKR
# - market_type: spot
# - trade_direction: both
# - timeframe: 5m by default
# - leverage belongs in the product panel/config, not in this source.
#
# The strategy uses four-way signals:
# - open_long / close_long
# - open_short / close_short
# This keeps long exits separate from short entries.
#
# ============================================================

my_indicator_name = "US Intraday EMA RSI"
my_indicator_description = "US stock intraday long/short EMA trend strategy with RSI confirmation."

# @param fast_len int 12 Fast EMA length
# @param slow_len int 36 Slow EMA length
# @param rsi_len int 14 RSI length
# @param rsi_floor float 52 Minimum RSI for long entries; short entries use 100 - this value
# @param exit_rsi float 48 RSI weakness exit threshold
# @param min_volume_ratio float 0.8 Minimum volume ratio versus rolling average

# @strategy stopLossPct 0.01
# @strategy takeProfitPct 0.02
# @strategy entryPct 0.2
# @strategy trailingEnabled true
# @strategy trailingStopPct 0.008
# @strategy trailingActivationPct 0.015
# @strategy tradeDirection both

df = df.copy()

fast_len = int(params.get("fast_len", 12))
slow_len = int(params.get("slow_len", 36))
rsi_len = int(params.get("rsi_len", 14))
rsi_floor = float(params.get("rsi_floor", 52.0))
exit_rsi = float(params.get("exit_rsi", 48.0))
min_volume_ratio = float(params.get("min_volume_ratio", 0.8))

ema_fast = df["close"].ewm(span=fast_len, adjust=False).mean()
ema_slow = df["close"].ewm(span=slow_len, adjust=False).mean()

delta = df["close"].diff()
gain = delta.clip(lower=0).ewm(alpha=1 / rsi_len, adjust=False).mean()
loss = (-delta.clip(upper=0)).ewm(alpha=1 / rsi_len, adjust=False).mean()
rs = gain / loss.replace(0, np.nan)
rsi = 100 - (100 / (1 + rs))

volume_avg = df["volume"].rolling(slow_len).mean()
volume_ok = df["volume"] >= volume_avg * min_volume_ratio

trend_cross_up = (ema_fast > ema_slow) & (ema_fast.shift(1) <= ema_slow.shift(1))
trend_cross_down = (ema_fast < ema_slow) & (ema_fast.shift(1) >= ema_slow.shift(1))

short_rsi_ceiling = 100.0 - rsi_floor
short_exit_rsi = 100.0 - exit_rsi

raw_open_long = trend_cross_up & (rsi >= rsi_floor) & volume_ok
raw_close_long = trend_cross_down | (rsi < exit_rsi)
raw_open_short = trend_cross_down & (rsi <= short_rsi_ceiling) & volume_ok
raw_close_short = trend_cross_up | (rsi > short_exit_rsi)

open_long = (raw_open_long.fillna(False) & (~raw_open_long.shift(1).fillna(False))).astype(bool)
close_long = (raw_close_long.fillna(False) & (~raw_close_long.shift(1).fillna(False))).astype(bool)
open_short = (raw_open_short.fillna(False) & (~raw_open_short.shift(1).fillna(False))).astype(bool)
close_short = (raw_close_short.fillna(False) & (~raw_close_short.shift(1).fillna(False))).astype(bool)

df["open_long"] = open_long
df["close_long"] = close_long
df["open_short"] = open_short
df["close_short"] = close_short

# Keep buy/sell markers for chart compatibility.
df["buy"] = (open_long | close_short).astype(bool)
df["sell"] = (close_long | open_short).astype(bool)

open_long_marks = [df["low"].iloc[i] * 0.995 if open_long.iloc[i] else None for i in range(len(df))]
close_long_marks = [df["high"].iloc[i] * 1.005 if close_long.iloc[i] else None for i in range(len(df))]
open_short_marks = [df["high"].iloc[i] * 1.005 if open_short.iloc[i] else None for i in range(len(df))]
close_short_marks = [df["low"].iloc[i] * 0.995 if close_short.iloc[i] else None for i in range(len(df))]

output = {
    "name": my_indicator_name,
    "plots": [
        {
            "name": f"EMA{fast_len}",
            "data": ema_fast.fillna(0).tolist(),
            "color": "#1890ff",
            "overlay": True,
        },
        {
            "name": f"EMA{slow_len}",
            "data": ema_slow.fillna(0).tolist(),
            "color": "#faad14",
            "overlay": True,
        },
        {
            "name": "RSI",
            "data": rsi.fillna(0).tolist(),
            "color": "#722ed1",
            "overlay": False,
        },
        {
            "name": "Volume Avg",
            "data": volume_avg.fillna(0).tolist(),
            "color": "#13c2c2",
            "overlay": False,
            "type": "line",
        },
    ],
    "signals": [
        {"type": "buy", "text": "L", "data": open_long_marks, "color": "#00E676"},
        {"type": "sell", "text": "XL", "data": close_long_marks, "color": "#ff7a45"},
        {"type": "sell", "text": "S", "data": open_short_marks, "color": "#FF5252"},
        {"type": "buy", "text": "XS", "data": close_short_marks, "color": "#13c2c2"},
    ],
    "calculatedVars": {
        "defaultMarket": "USStock",
        "defaultBroker": "IBKR",
        "defaultTimeframe": "5m",
        "defaultTradeDirection": "both",
    },
}
