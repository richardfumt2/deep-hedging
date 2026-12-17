# Project overview

**Risk-Aware Reinforcement Learning for Dynamic Put Option Hedging under Stochastic Market Regimes**  
**Dianhong Fu (df2919)**

The research question is whether a neural stock-position policy can reduce the terminal P&L variance of a long put and its hedge, after trading costs, compared with standard hedging rules. This is a simulation study, not a stock-price prediction or profit-maximization project.

## 1. Environment

Simulate a generic underlying stock using geometric Brownian motion, a high-volatility diffusion regime, and diffusion with jumps. Each episode begins at stock price and strike 100 and lasts 20 daily intervals. The put is European-style and has an assumed 100-share multiplier.

Calm, high-volatility, and jump-stress episodes are sampled equally during training. Each episode's regime remains fixed. In the jump cases, realized jumps raise next-period volatility, which then relaxes toward its base level. A more severe jump regime is held out from training and validation. The exact distributions, compensator, parameters, and seeds are in `METHODOLOGY.md`.

## 2. Agent

Train a neural-network hedging policy to adjust the stock position against one long put. The agent observes current moneyness, time remaining, volatility, previous inventory, cash, the last return, and the cost rate. It does not observe future returns or the regime label.

The main network learns a bounded adjustment to the Black–Scholes delta hedge. Its two hidden layers each contain 32 units. It starts at delta and learns from final portfolio outcomes, not supervised target positions. The long-put stock hedge is positive and constrained to zero through 100 shares.

## 3. Objective

Minimize the variance of terminal net portfolio P&L. The ledger includes option purchase financing and stock opening, rebalancing, and liquidation costs. The default stock trading cost is 10 basis points of traded notional. Costs enter net P&L rather than a separate turnover penalty.

The policy uses pathwise episodic policy gradients through the known cash-account equations. This is not PPO, DQN, or delta regression. The variance is centered across the training-regime mixture, including differences in regime-specific means. It is not mean squared P&L around zero and does not directly minimize expected shortfall.

## 4. Baselines

Compare the learned policy with current-volatility Black–Scholes daily delta hedging, static initial-delta hedging, and a transaction-cost-aware no-trade band. No hedge and initial-volatility daily delta provide additional references. The no-trade threshold is selected on validation data; the selected threshold is zero, so it matches daily delta in the reported experiment.

The neural comparisons test a direct actor, frozen volatility information, and training only on calm GBM. All methods use the same cost accounting and held-out stock paths.

## 5. Experiments

Compare policies in calm, high-volatility, and jump-stress conditions, with severe jumps as a separate distribution-shift test. Four neural designs are each trained with three seeds. Every scenario uses 10,000 shared test paths. Report terminal variance first, then mean P&L, tail losses, costs, and turnover. A paired bootstrap measures path uncertainty conditional on the fitted policies.

The main policy's mean variance reductions versus daily delta are −5.95% in calm GBM, +0.15% in high volatility, +2.53% in jump stress, and +0.36% in severe jumps. A negative reduction is worse. The lower jump-case variance comes with slightly worse expected shortfall. The finding is a limited, regime-dependent improvement, not general dominance of delta hedging.

All results are synthetic. In jump regimes the initial option mark is a Black–Scholes approximation, not a calibrated jump-model price. Positive simulated mean P&L is therefore not evidence of a profitable market strategy.
