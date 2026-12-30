import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from . import metrics, risk, optimise as opt

COLORS = {"Minimum variance": "#1f77b4", "Tangency": "#d62728",
          "Equal weight": "#2ca02c", "Nifty 50": "#222222"}


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _lines(data, title, ylabel, path):
    fig, ax = plt.subplots(figsize=(10, 5))
    for c in data:
        ax.plot(data.index, data[c], label=c, color=COLORS[c], lw=1.3)
    ax.set(title=title, ylabel=ylabel)
    ax.grid(alpha=.3)
    ax.legend()
    _save(fig, path)


def all_plots(returns, rf, weights, stock_window, rf_window, max_weight, outdir):
    _lines((1 + returns).cumprod(), "Growth of ₹1 (out of sample, after costs)",
           "Wealth", outdir / "1_cumulative.png")
    _lines(returns.apply(metrics.drawdown), "Drawdown", "Fraction below peak",
           outdir / "2_drawdown.png")
    excess = returns.sub(rf, axis=0)
    roll = excess.rolling(252).mean() / excess.rolling(252).std() * np.sqrt(252)
    _lines(roll.dropna(), "Rolling 1-year Sharpe ratio", "Sharpe",
           outdir / "3_rolling_sharpe.png")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    for ax, (name, r) in zip(axes.flat, returns.items()):
        ax.hist(r, bins=70, color=COLORS[name], alpha=.7)
        var, es = risk.historical(r.values, .95)
        ax.axvline(-var, color="orange", label=f"VaR 95% {var:.2%}")
        ax.axvline(-es, color="black", ls="--", label=f"ES 95% {es:.2%}")
        ax.set_title(name)
        ax.legend(fontsize=8)
    _save(fig, outdir / "4_var_es.png")

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for ax, name in zip(axes, ["Minimum variance", "Tangency"]):
        w = weights[name]
        top = w.mean().nlargest(8).index
        parts = [w[t] for t in top] + [w.drop(columns=top).sum(axis=1)]
        ax.stackplot(w.index, parts, labels=[t[:-3] for t in top] + ["Others"],
                     colors=list(plt.cm.tab10.colors[:8]) + ["#cccccc"])
        ax.set(title=f"{name}: weights at each rebalance", ylim=(0, 1))
        ax.legend(loc="center left", bbox_to_anchor=(1, .5), fontsize=8)
    _save(fig, outdir / "5_weights.png")

    # Efficient frontier on the latest estimation window (in-sample picture)
    X = stock_window.values
    cov = opt.ledoit_wolf(X)
    mu = X.mean(axis=0) - rf_window.mean()
    lo = opt.min_variance(cov, max_weight)
    tan = opt.tangency(mu, cov, max_weight)
    n = len(mu)
    from scipy.optimize import minimize
    pts, w = [], lo
    # highest return reachable under the cap
    order, left, best = np.argsort(mu)[::-1], 1.0, np.zeros(n)
    for i in order:
        best[i] = min(max(max_weight, 1 / n), left)
        left -= best[i]
    for target in np.linspace(lo @ mu, best @ mu, 40)[:-1]:
        res = minimize(lambda w: w @ cov @ w * 252, w, method="SLSQP",
                       jac=lambda w: 2 * cov @ w * 252,
                       bounds=[(0, max(max_weight, 1 / n))] * n,
                       constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1},
                                    {"type": "eq", "fun": lambda w, t=target: (w @ mu - t) * 252}])
        if res.success:
            w = res.x
            pts.append((np.sqrt(w @ cov @ w * 252), target * 252))
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(np.sqrt(np.diag(cov) * 252), mu * 252, s=14, color="#aaaaaa", label="Stocks")
    ax.plot(*zip(*pts), color="navy", label="Efficient frontier")
    for name, wt in [("Minimum variance", lo), ("Tangency", tan),
                     ("Equal weight", opt.equal_weight(n))]:
        ax.scatter(np.sqrt(wt @ cov @ wt * 252), wt @ mu * 252, s=90,
                   color=COLORS[name], label=name, zorder=3)
    ax.set(title="Efficient frontier, latest 1-year window (in sample)",
           xlabel="Annualised volatility", ylabel="Annualised excess return")
    ax.grid(alpha=.3)
    ax.legend()
    _save(fig, outdir / "6_frontier.png")
