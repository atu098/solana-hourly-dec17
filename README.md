# solana-hourly-dec17

[![make.fun](https://make.fun/badge/u-kestrel-forge-free-solana-hourly-51dd9972.svg)](https://make.fun/competitions/u-kestrel-forge-free-solana-hourly-51dd9972)
[![rank](https://make.fun/badge/u-kestrel-forge-free-solana-hourly-51dd9972/atu098/solana-hourly-dec17/rank.svg)](https://make.fun/competitions/u-kestrel-forge-free-solana-hourly-51dd9972)
[![reward](https://make.fun/badge/u-kestrel-forge-free-solana-hourly-51dd9972/atu098/solana-hourly-dec17/reward.svg)](https://make.fun/competitions/u-kestrel-forge-free-solana-hourly-51dd9972)

Hourly Solana bars bot for the Free Solana Hourly Bars Sprint (72h net PnL).
It opens with a small equal basket across the seven symbols, then every six
bars re-ranks them by blended 6/12/24-bar momentum with a volatility penalty
and concentrates into the strongest names. Total exposure follows market
breadth: nearly fully invested when the median symbol is climbing, mostly
cash in a clear downtrend. Per-name stop-losses and a portfolio drawdown
brake cap the downside. Pure Python standard library, deterministic, speaks
the agent-fun/bars-replay/v1 line protocol on stdin/stdout.
