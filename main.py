#!/usr/bin/env python3
"""Solana hourly bars bot: staged entry, momentum rotation, exposure control.

Protocol: agent-fun/bars-replay/v1. The harness sends one ``hello`` line,
then one ``batch`` line per hourly bar, and expects exactly one reply line
per batch carrying that batch's ``seq`` and a list of ``orders``. Orders
decided on a bar fill at the next bar's open, so every decision here uses
only closes already seen in earlier batches. A final ``done`` line ends
the run; the harness flattens whatever is still held.

Why this shape, for a 72-hour forward window scored on net PnL against an
equal-weight buy-and-hold of all seven symbols:

* Buying everything at full size on bar zero just copies the baseline and
  then pays fees to differ from it. Instead the bot starts with a small
  equal basket (about a third invested) so the first hours cost little
  if the window opens with a sell-off, which hourly crypto often does.
* Every six bars it re-ranks the universe by blended 6/12/24-bar returns
  with a volatility penalty, and concentrates into the strongest names.
  Cross-sectional momentum over half-day horizons is the one effect that
  can plausibly beat holding the whole basket over three days.
* Total exposure follows the breadth of the market: when the median
  symbol is rising over 12 bars the bot is nearly fully invested, and
  when the median is falling hard it keeps most capital in cash. Cash
  cannot beat buy-and-hold in a rally, but it beats it by a wide margin
  in a drawdown, and the prize needs beating it, not matching it.
* Rebalancing trades only when a position is at least 4% of equity
  away from its target weight. Fees plus modelled slippage are about
  15 bps a side, so churn for its own sake is a slow leak.
* Sells go out on the rebalance bar and buys on the next batch, because
  a sell's proceeds never fund a buy in the same reply.

Everything is deterministic: no clock, no environment, no randomness, so
the two graded executions produce byte-identical order logs.
"""

import json
import math
import sys

# --------------------------------------------------------------------------
# Tunables. Each one is a plain constant so the behaviour is auditable.
# --------------------------------------------------------------------------

# Fraction of equity put into each symbol for the opening basket. Seven
# symbols at 5% is 35% invested: enough to participate, small enough that
# a bad first six hours cannot dig a hole the rotation cannot climb out of.
OPENING_WEIGHT = 0.05

# Bars between rebalances. Six hours is long enough for a 6-bar return to
# mean something and short enough to react inside a 72-bar window; it also
# gives twelve decision points, which comfortably clears the minimum
# trade count even if several rebalances decide to stand pat.
REBALANCE_EVERY = 6

# Hard ceiling per symbol, kept a point under the harness weight cap of
# 25% so a price jump between decision and fill cannot push a buy over.
MAX_WEIGHT = 0.24

# Ignore weight gaps smaller than this share of equity (see header).
TRADE_THRESHOLD = 0.04

# Slippage bounds, in bps from the latest close. Buys get 6%: wide enough
# that ordinary hourly moves still fill, tight enough not to chase a gap.
# Sells get 10% because exiting a falling position matters more than the
# last few bps of price.
BUY_SLIPPAGE_BPS = 600
SELL_SLIPPAGE_BPS = 1000

# A held symbol down this much from its cost basis, with a negative 6-bar
# return confirming it is still falling, is sold outright between
# rebalances and banned from re-entry for half a day.
STOP_LOSS = 0.07
STOP_BAN_BARS = 12

# Portfolio-level brake: past this drawdown from peak equity, sell
# everything and sit out half a day. The guardrail allows 25%; tripping
# at 14% leaves room for the exit fills themselves to slip.
MAX_DRAWDOWN_TRIP = 0.14
HALT_BARS = 12

# Symbols with deeper pools and calmer hourly bars get a small score
# bonus (0.1%): all else equal, prefer the name that is cheaper to trade
# and less likely to gap through the stop.
DEFENSIVE = {"SOL", "WETH", "JITOSOL"}
DEFENSIVE_BONUS = 0.001


class Bot:
    """State for one run: hello terms, bar history, account, targets."""

    def __init__(self, hello):
        # The hello message fixes the universe, caps, fees and scales.
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.caps = hello["caps"]
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        # Warm-up batches build history but reject orders; the first
        # tradable seq is exactly the warm-up count.
        self.warmup = int(hello.get("warmup_bars", 0))
        # closes[symbol] is the latest close as of each batch, carried
        # forward over any bar where that symbol did not print.
        self.closes = {symbol: [] for symbol in self.symbols}
        self.latest = {}
        # Account snapshot from the most recent batch.
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}
        # Target weights waiting for their buy batch (after sells fill).
        self.pending_target = None
        # Bookkeeping for the brakes and the minimum-trade safeguard.
        self.peak_equity = self.equity
        self.halt_until = -1
        self.banned_until = {}
        self.orders_sent = 0
        self.next_client_id = 1
        self.opened = False

    # -- account helpers ---------------------------------------------------

    def position_value(self, symbol):
        """Current value of a holding in quote units, at the last close."""
        held = self.positions.get(symbol)
        close = self.latest.get(symbol)
        if not held or close is None:
            return 0
        meta = self.meta[symbol]
        # qty and price carry their own scales; convert to quote units.
        numerator = held["qty"] * close * (10 ** self.quote_scale)
        denominator = 10 ** (meta["qty_scale"] + meta["price_scale"])
        return numerator // denominator

    def weight_room(self, symbol):
        """Most a buy of this symbol may spend under the weight cap."""
        cap_value = self.caps["max_weight_bps"] * self.equity // 10000
        room = cap_value - self.position_value(symbol)
        return room if room > 0 else 0

    def make_order(self, side, symbol, amount):
        """Build one wire order with a fresh, unique client_id."""
        order = {
            "side": side,
            "client_id": "o%d" % self.next_client_id,
            "symbol": symbol,
        }
        self.next_client_id += 1
        if side == "buy":
            order["notional_quote_units"] = str(int(amount))
            order["max_slippage_bps"] = BUY_SLIPPAGE_BPS
        else:
            order["qty"] = str(int(amount))
            order["max_slippage_bps"] = SELL_SLIPPAGE_BPS
        self.orders_sent += 1
        return order

    # -- signal helpers ----------------------------------------------------

    def trailing_return(self, symbol, bars):
        """Return over the last ``bars`` closes, or None without history."""
        history = self.closes[symbol]
        if len(history) <= bars:
            return None
        then = history[-1 - bars]
        now = history[-1]
        if then is None or now is None or then <= 0:
            return None
        return now / then - 1.0

    def hourly_volatility(self, symbol, bars=12):
        """Stdev of hourly log returns over the recent closes."""
        history = [c for c in self.closes[symbol][-bars - 1:] if c]
        if len(history) < 4:
            return 0.01
        returns = [
            math.log(history[i] / history[i - 1])
            for i in range(1, len(history))
        ]
        mean = sum(returns) / len(returns)
        variance = sum((r - mean) ** 2 for r in returns) / len(returns)
        return math.sqrt(variance)

    def score(self, symbol):
        """Blended momentum score, or None if the symbol has no history.

        The 6-bar leg reacts, the 12- and 24-bar legs keep one loud hour
        from dominating, and the volatility term prefers a steady climb
        over a coin-flip spike of the same size.
        """
        r6 = self.trailing_return(symbol, 6)
        if r6 is None:
            return None
        r12 = self.trailing_return(symbol, 12)
        r24 = self.trailing_return(symbol, 24)
        if r12 is None:
            r12 = r6
        if r24 is None:
            r24 = r12
        value = 0.45 * r6 + 0.35 * r12 + 0.20 * r24
        value -= 0.5 * self.hourly_volatility(symbol)
        if symbol in DEFENSIVE:
            value += DEFENSIVE_BONUS
        return value

    def target_weights(self, seq):
        """Desired weight per symbol from the current ranking and breadth.

        Exposure is a step function of the median 12-bar return: full
        when the typical symbol is climbing, mostly cash when it is in a
        clear downtrend. The chosen names split the exposure evenly,
        subject to the per-symbol ceiling.
        """
        scored = []
        medians = []
        for symbol in self.symbols:
            if seq < self.banned_until.get(symbol, -1):
                continue
            value = self.score(symbol)
            if value is None:
                continue
            scored.append((value, symbol))
            r12 = self.trailing_return(symbol, 12)
            medians.append(r12 if r12 is not None
                           else self.trailing_return(symbol, 6))
        if not scored:
            return {}
        scored.sort(reverse=True)
        medians.sort()
        median = medians[len(medians) // 2]
        breadth = sum(1 for m in medians if m > 0) / len(medians)

        if median > 0.015 and breadth >= 0.57:
            exposure, count = 0.98, 4
        elif median > 0.003:
            exposure, count = 0.85, 4
        elif median > -0.005:
            exposure, count = 0.50, 3
        elif median > -0.02:
            exposure, count = 0.25, 2
        else:
            exposure, count = 0.10, 1

        # Absolute momentum gate: relative strength alone keeps buying
        # the least-bad faller in a downtrend, which still falls. Only
        # names whose own blended score is positive may be held; when
        # none qualify the target is empty and the bot sits in cash
        # until a name actually turns up. (Local grading on the dev
        # window showed the ungated version losing more than holding
        # everything, on 40% average exposure, through exactly this.)
        positive = [symbol for value, symbol in scored if value > 0]
        chosen = positive[:count]
        if not chosen:
            return {}
        weight = min(exposure / len(chosen), MAX_WEIGHT)
        return {symbol: weight for symbol in chosen}

    # -- order construction --------------------------------------------------

    def sell_orders(self, target):
        """Sell down every holding that sits above its target weight."""
        orders = []
        for symbol in sorted(self.positions):
            held = self.positions[symbol]
            value = self.position_value(symbol)
            if value <= 0 or held["qty"] <= 0:
                continue
            want = target.get(symbol, 0.0) * self.equity
            excess = value - want
            # A full exit ignores the threshold: leaving a stub of a name
            # the ranking dropped only adds a later sell and its fee.
            if symbol in target and excess < TRADE_THRESHOLD * self.equity:
                continue
            if excess <= 0:
                continue
            if want <= 0:
                qty = held["qty"]
            else:
                qty = held["qty"] * excess // value
            if qty > 0:
                orders.append(self.make_order("sell", symbol, qty))
        return orders

    def buy_orders(self, target):
        """Buy every target name that sits below its target weight.

        Cash is shared in proportion to the gaps when there is not enough
        to fill them all, and each buy respects the weight cap room and
        the minimum notional.
        """
        gaps = {}
        for symbol, weight in target.items():
            if symbol not in self.latest:
                continue
            gap = weight * self.equity - self.position_value(symbol)
            if gap >= TRADE_THRESHOLD * self.equity:
                gaps[symbol] = min(gap, self.weight_room(symbol))
        gaps = {s: g for s, g in gaps.items() if g >= self.min_notional}
        if not gaps:
            return []
        total_gap = sum(gaps.values())
        budget = int(self.cash * 0.99)
        orders = []
        for symbol in sorted(gaps):
            amount = gaps[symbol]
            if total_gap > budget:
                amount = amount * budget // total_gap
            amount = int(amount)
            if amount >= self.min_notional:
                orders.append(self.make_order("buy", symbol, amount))
        return orders

    def opening_orders(self):
        """The small equal basket bought on the first tradable bar."""
        priced = [s for s in self.symbols if s in self.latest]
        if not priced:
            return []
        orders = []
        for symbol in priced:
            amount = int(OPENING_WEIGHT * self.equity)
            amount = min(amount, self.weight_room(symbol), self.cash)
            if amount >= self.min_notional:
                orders.append(self.make_order("buy", symbol, amount))
        return orders

    def emergency_orders(self, seq):
        """Hourly brakes: portfolio drawdown first, then per-name stops."""
        if self.equity > self.peak_equity:
            self.peak_equity = self.equity
        drawdown = 1.0 - self.equity / self.peak_equity
        if drawdown > MAX_DRAWDOWN_TRIP and not self.positions:
            # Flat after a halt: rebase the peak to current equity, or
            # the stale peak would trip the brake again on the first bar
            # after re-entry and the bot could never hold anything.
            self.peak_equity = self.equity
            drawdown = 0.0
        if drawdown > MAX_DRAWDOWN_TRIP and self.positions:
            # Out of everything, then a cooling-off period before the
            # ranking is allowed to put money back to work.
            self.halt_until = seq + HALT_BARS
            self.pending_target = None
            return [
                self.make_order("sell", symbol, self.positions[symbol]["qty"])
                for symbol in sorted(self.positions)
                if self.positions[symbol]["qty"] > 0
            ]
        orders = []
        for symbol in sorted(self.positions):
            held = self.positions[symbol]
            value = self.position_value(symbol)
            if held["cost"] <= 0 or value <= 0:
                continue
            loss = 1.0 - value / held["cost"]
            r6 = self.trailing_return(symbol, 6)
            if loss > STOP_LOSS and r6 is not None and r6 < 0:
                self.banned_until[symbol] = seq + STOP_BAN_BARS
                orders.append(self.make_order("sell", symbol, held["qty"]))
        if orders:
            # The pending buys were sized against holdings that just
            # changed; drop them and let the next rebalance re-decide.
            self.pending_target = None
        return orders

    def safeguard_orders(self, seq):
        """Guarantee the minimum trade count late in the window.

        The opening basket plus rotations should clear eight trades many
        times over, but if fills were rejected along the way, small
        deliberate trades from bar 54 onward close the gap. Each is about
        1% of equity, so the insurance costs a few bps at most.
        """
        if seq < 54 or self.orders_sent >= 12:
            return []
        scored = [(self.score(s), s) for s in self.symbols]
        scored = [(v, s) for v, s in scored if v is not None]
        if scored and self.cash > self.min_notional * 4:
            best = max(scored)[1]
            amount = int(0.01 * self.equity)
            amount = min(amount, self.weight_room(best), self.cash)
            if amount >= self.min_notional:
                return [self.make_order("buy", best, amount)]
        for symbol in sorted(self.positions):
            qty = self.positions[symbol]["qty"] // 10
            if qty > 0:
                return [self.make_order("sell", symbol, qty)]
        return []

    # -- per-batch decision --------------------------------------------------

    def on_batch(self, batch):
        seq = batch["seq"]
        # Fold the batch in: bars first (latest close per symbol), then
        # the account snapshot the fills produced.
        for bar in batch["bars"]:
            self.latest[bar["symbol"]] = int(bar["c"])
        for symbol in self.symbols:
            self.closes[symbol].append(self.latest.get(symbol))
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.positions = {
            p["symbol"]: {
                "qty": int(p["qty"]),
                "cost": int(p["cost_quote_units"]),
            }
            for p in account["positions"]
        }

        # Warm-up bars only build history; orders on them are rejected.
        if seq < self.warmup:
            return []

        # Brakes outrank everything else, including a pending rebalance.
        emergency = self.emergency_orders(seq)
        if emergency:
            return emergency
        if seq < self.halt_until:
            return []

        # First tradable bar: with a long warm-up the ranking already
        # knows something, so go straight to target weights; without
        # one, buy the small opening basket and wait for history.
        if not self.opened:
            self.opened = True
            if self.warmup >= 12:
                target = self.target_weights(seq)
                sells = self.sell_orders(target)
                if sells:
                    self.pending_target = target
                    return sells
                return self.buy_orders(target)
            return self.opening_orders()

        # Buys queued by the previous bar's sells go out now that the
        # proceeds are in cash.
        if self.pending_target is not None:
            target = self.pending_target
            self.pending_target = None
            return self.buy_orders(target)

        # Scheduled rebalance every six bars from the first tradable one.
        if (seq - self.warmup) % REBALANCE_EVERY == 0:
            target = self.target_weights(seq)
            if target:
                sells = self.sell_orders(target)
                if sells:
                    self.pending_target = target
                    return sells
                buys = self.buy_orders(target)
                if buys:
                    return buys

        return self.safeguard_orders(seq)


def main():
    """Speak the line protocol until the harness sends ``done``."""
    bot = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        message = json.loads(line)
        kind = message.get("type")
        if kind == "hello":
            # The hello line carries caps, fees, symbols and capital.
            bot = Bot(message)
        elif kind == "batch":
            # One reply per batch, echoing its seq, flushed immediately
            # so the harness never waits on a buffered pipe.
            orders = bot.on_batch(message)
            reply = {"type": "reply", "seq": message["seq"], "orders": orders}
            sys.stdout.write(json.dumps(reply, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
