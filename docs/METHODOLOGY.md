# Exact methodology and synthetic data protocol

Author: Dianhong Fu (df2919). Version 1.3.0.

This document describes how the synthetic data are generated and how the hedging experiment is run. The numerical setup is unchanged from version 1.2.0. The five research themes are summarized in `PROJECT_OVERVIEW.md`.

## 1. Contract and portfolio convention

The main experiment is one **long European-style put**, not a protective-put purchase for an existing fixed stock holding. Strike K=100, initial stock S0=100, expiry T=20/252 years, daily interval dt=1/252, multiplier M=100, interest rate r=0, no dividends. Option position q=+1. Every policy chooses an inventory fraction a in [0,1], so the signed stock position per option-share is h=q*a and the number of shares is M*h. For the long put, this means 0 to 100 stock shares. Fractional shares and unlimited financing at r are assumed.

The current-volatility Black–Scholes put delta is Phi(d1)-1, with d1=[log(S/K)+(r+sigma^2/2)*tau]/(sigma*sqrt(tau)). The offsetting stock hedge is -q*delta. The initial premium is P0=K*exp(-rT)*Phi(-d2)-S0*Phi(-d1), with d2=d1-sigma0*sqrt(T). Terminal payoff is max(K-ST,0). No interim option prices are needed for the terminal-payoff ledger.

The European-style payoff is a modeling choice, not a representation of American exercise/assignment or of a particular exchange-traded contract. The 100-share multiplier is an experiment assumption; corporate actions and adjusted contracts are not modeled.

## 2. Stochastic process

For each independent episode draw a regime R. Training and validation use uniform probabilities over the first three rows; each held-out scenario fixes one row for all paths.

| Regime | Initial/base sigma | Daily jump probability p | Log-jump mean muJ | Log-jump SD sdJ | Post-event sigma |
|---|---:|---:|---:|---:|---:|
| gbm | .45 | 0 | 0 | 0 | .45 |
| high_vol | .80 | 0 | 0 | 0 | .80 |
| jump | .45 | .04 | −.04 | .08 | .90 |
| ood_jump | .65 | .08 | −.06 | .13 | 1.20 |

At each step t draw independent Zt~N(0,1), It~Bernoulli(p), and Yt~N(muJ,sdJ^2), independent across paths and times conditional on R. The code consumes draws even in zero-jump regimes, so reproducing the mathematical distribution alone is not sufficient for bitwise matching: use the supplied generator.

```
A = log(1 - p + p*exp(muJ + 0.5*sdJ**2))
log(S[t+1]/S[t]) = (r - 0.5*sigma[t]**2)*dt
                  + sigma[t]*sqrt(dt)*Z[t] + I[t]*Y[t] - A
sigma[t+1] = sigma_post                         if I[t] == 1
             sigma_base + .85*(sigma[t]-sigma_base) otherwise
```

The independent Gaussian diffusion factor has conditional expectation exp(r*dt) before the jump factor, and E[exp(IY)]=1-p+p*exp(muJ+sdJ^2/2). Subtracting A therefore gives E[S[t+1]/S[t] | current complete state]=exp(r*dt). The compensator uses a per-step Bernoulli probability, not a Poisson intensity multiplied by dt a second time. The construction permits at most one jump per daily interval.

Volatility is an exact observable simulator state, not an implied-volatility estimate. An event changes the price on t→t+1, then changes observable volatility at t+1. The hedge at t never uses that upcoming event. The regime is fixed within each episode but not exposed as a feature. The observation process under the regime mixture is therefore partially observed; no claim is made that a feedforward seven-feature vector is a sufficient Markov state.

**No data are calibrated to any traded asset.** There are no market dates, real returns, event labels, historical option quotes, or provider dependencies. The `market.py` name denotes this synthetic generator, not an external data client.

## 3. Self-financing ledger

Calculations are per option-share until multiplying once by M. Initially cash b=-q*P0 and stock inventory h_previous=0. At each decision:

```
trade = h - h_previous
fee = kappa*S*abs(trade)
cash_after_funding = (cash - trade*S - fee)*exp(r*dt)
```

At expiry:

```
X = M*exp(-r*T)*(cash + h_previous*S_T
                - kappa*S_T*abs(h_previous) + q*max(K-S_T,0))
```

The stock cost kappa=.001 is 10 basis points of traded notional. Opening, intermediate rebalancing, and liquidation all cost money. Costs are nonnegative for both buys and sells. Total cost diagnostics discount each fee at its own time; turnover counts absolute shares traded including liquidation. Option entry is at its model mark, with no simulated option bid–ask spread, commission, or early exercise.

The financed portfolio begins with zero net value before costs. For r=0 the terminal ledger equals the option value change plus sum h_t*(S[t+1]-S[t]) minus every fee. For nonzero r the independently tested discounted-gains formula matches the financed ledger.

## 4. Policy and optimization

Features at time t are `[log(S/K)/.25, tau/T, sigma/.5, h_previous/q, cash/S0, last_log_return/.05, kappa/.001]`. The initial return is zero. Features depend only on information already available at the decision.

A 7–32–32–1 fully connected network has tanh hidden activations. The residual policy uses `clip(-put_delta + .35*tanh(network),0,1)`. Its output-layer weights/bias start at zero, so the initial actor exactly equals delta hedging. There is no imitation/pretraining loss. The direct-actor ablation uses a sigmoid output and begins at .5. The frozen-volatility actor replaces both the analytic delta's volatility and the network's volatility feature with initial volatility; it still observes prices, returns, inventory, and cash.

The objective is Var(X), estimated by unbiased sample variance of X/(M*S0) across independent full episodes. Scaling by the fixed M*S0 changes numerical conditioning, not the minimizer. The gradient of the centered sample mean cancels, giving `2/(N-1) * sum((x_i-mean(x))*grad(x_i))`. PyTorch differentiates the entire action/inventory/cash recursion, without detaching previous holdings or cash. Costs and clipping are differentiated almost everywhere with subgradients at kinks.

This is pathwise episodic policy search in a known differentiable controlled system. Exogenous prices do not depend on the small agent's actions, so their transition model does not need to be differentiated to calculate action effects. It is not a model-free actor–critic algorithm. Terminal variance is a non-additive distributional objective; this implements a precommitment objective, not a Bellman-optimal policy proven to remain dynamically optimal under every later conditioning event.

All learned designs receive 400 updates, batch size 512, Adam learning rate .001, gradient-norm clipping at 1. Every 20 updates (and update zero) validation variance is recorded. Only a strict validation improvement replaces the checkpoint. The model class/action bounds and finite training budget do not guarantee a local or global minimum.

## 5. What the mixture objective means

The training loss centers over the whole episode mixture:

`Var(X) = E_R[Var(X | R)] + Var_R(E[X | R])`.

It is not an average of independently centered regime variances. Initial option marks are Black–Scholes even for jump regimes, so valuation mismatch influences regime means and hence mixture variance. A constant premium change shifts P&L for a fixed action sequence, but cash is a policy input, so a changed premium can also alter learned actions. No claim of premium-invariant optimal policies is made. Mean profits under the assumed entry price are not evidence of alpha or real-market arbitrage.

## 6. Random numbers, model selection, and evaluation

Every run seeds Python, NumPy, and PyTorch with its training seed, enables deterministic algorithms, and uses CPU float32/two threads. Path generation uses its own CPU torch.Generator; global initialization does not consume validation/test generator streams.

| Purpose | Seed/protocol |
|---|---|
| Training initializations | 0, 1, 2 |
| Update u (1..400), initialization seed s | 100000 + 10000*s + u |
| Validation | 700001, fixed mixed regime, 4096 paths |
| Calm test | 900001, 10000 paths |
| High-volatility test | 900002, 10000 paths |
| Jump test | 900003, 10000 paths |
| Severe-jump test | 900004, 10000 paths |
| Paired bootstrap | NumPy default_rng(4321), 500 replicates |

Four designs are residual/mixed, direct/mixed, frozen-volatility/mixed, residual/calm-GBM, each at all three initialization seeds. Even the GBM-only design uses the same mixed validation deployment distribution. All designs receive common within-design training draws for a given seed and common validation/test paths. Validation selects updates 300,360,320 for the main actor; 400,400,400 for the direct actor; and zero for all GBM-only actors. Selecting zero is retained honestly, not replaced by a favorable training step.

Five analytic baselines are no hedge, static initial delta, current-volatility daily delta, initial-volatility daily delta, and a no-trade delta band. The band is selected using mixed validation variance from [0,.025,.05,.10,.15,.20]; zero wins. The baseline is therefore identical to daily delta for this experiment. There are 5+12=17 policy outcomes per scenario and 68 saved terminal-P&L arrays in total.

The severe-jump scenario is excluded from training and validation. It is an exploratory distribution-shift check, not proof of general robustness. No test outcome selects a checkpoint or hyperparameter. All 12 runs are included.

## 7. Statistics, plots, and results

Variance uses ddof=1. Variance reduction is 100*(1-mean_agent_variance/delta_variance). Learned summary metrics average over fitted policies; their seed SD describes variability across only three trained instances. Expected-shortfall loss averages the largest ceil(.05*n) values of -X. Negative ES loss is possible when even the worst outcomes are profits; it is not forced to be positive.

Bootstrap path indices are resampled jointly for delta and every fitted seed, then each policy's variance is computed before averaging the learned variances. This preserves common-path pairing. The resulting percentile interval conditions on fitted policies; it is not a hierarchical interval over random policy seeds. Four scenario intervals are descriptive/exploratory and are not multiplicity-adjusted confirmatory tests.

Cost sensitivity uses 0,5,10,25,50 bps on the same jump paths without retraining a model trained only at 10 bps. The density figure averages three fitted policy distributions on the same market paths; repeated path indices are not counted as new independent observations for inferential statistics. Numerical report tables and macros are regenerated directly from the CSVs; no outcome is manually substituted.

## 8. Reproduction checks and limits

The current fresh run uses the same model code, configuration, seeds, and recorded package versions as the reference study, but its floating-point outputs are not bit-for-bit identical. The first rerun's largest per-path terminal-P&L difference was $0.00543212890625 per contract; its largest weight difference was about 3.61e-6. All selected checkpoint updates were unchanged. The precise source of these last-bit differences was not isolated.

The reproduction command now records both strict equality and numerical agreement. Its default numerical mode uses these declared tolerances:

| Quantity | Absolute tolerance | Relative tolerance |
|---|---:|---:|
| Model weights | 1e-5 | 1e-5 |
| Per-path terminal P&L | $0.01 per contract | 0 |
| General numerical statistics | 1e-4 in the statistic's units | 1e-5 |
| Variance-reduction percentages and bootstrap bounds | 0.002 percentage points | 1e-5 |
| Across-seed SD of variance | 0.02 dollars squared | 1e-5 |

Seeds, selected steps, configuration, labels, and array shapes must match exactly. Expected missing standard deviations for single-seed baselines and the initial training-loss placeholder are matched as NaNs; unexpected infinities fail. Reference files are not rewritten. Add `--comparison exact` to require strict equality instead.

The tolerances separate numerical reproduction from bitwise identity; they are not confidence intervals or permission to change the model. Tests reject larger changes, changed seeds, different selected checkpoints, and altered configurations. Plot and PDF byte/text equality are reported separately because small numerical changes can affect rendering or the last printed decimal. The paper supplied here is built from the preserved reference outputs.

Full CPU build information and pinned installed dependencies are included. A network-fresh installation, other operating systems, and GPU execution were not tested.
