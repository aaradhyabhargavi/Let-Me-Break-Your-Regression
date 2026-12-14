import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
from linearmodels.iv import IV2SLS

SEED = 42      # same seed = same results every run
N = 200        # observations in each sample
REPS = 2000    # number of samples per scenario
BETA = 2.0     # the TRUE effect of x1 on y


def ar1(rng, phi=0.7):
    """A series where each value depends on the previous one (variance 1)."""
    shocks = rng.normal(0, 1, N)
    series = shocks.copy()
    for t in range(1, N):
        series[t] = phi * series[t - 1] + np.sqrt(1 - phi**2) * shocks[t]
    return series


def make_data(scenario, rng):
    """Build one fake dataset. Returns (y, X, z); z is the instrument, if any."""
    x1 = rng.normal(0, 1, N)
    # x2 is correlated with x1; the correlation is extreme under multicollinearity
    rho = 0.97 if scenario == "Multicollinearity" else 0.6
    x2 = rho * x1 + np.sqrt(1 - rho**2) * rng.normal(0, 1, N)

    error = rng.normal(0, 2, N)
    if scenario.startswith("Heteroskedasticity"):
        error = error * x1**2 / np.sqrt(3)   # spread grows as x1 moves from 0

    z = None
    if scenario.startswith("Autocorrelation"):
        x1 = ar1(rng)                        # x1 must be persistent too
        x2 = rho * x1 + np.sqrt(1 - rho**2) * rng.normal(0, 1, N)
        error = 2 * ar1(rng)
    elif scenario.startswith("Endogeneity"):
        x2 = rng.normal(0, 1, N)
        z = rng.normal(0, 1, N)              # moves x1, unrelated to the error
        v = rng.normal(0, 1, N)              # hidden factor in both x1 and error
        x1 = 0.6 * x2 + 0.6 * z + np.sqrt(0.28) * v
        error = 2 * (0.7 * v + np.sqrt(0.51) * rng.normal(0, 1, N))

    y = 1 + BETA * x1 + 1.5 * x2 + error

    if scenario == "Omitted variable":
        X = sm.add_constant(x1)              # x2 is left out
    else:
        X = sm.add_constant(np.column_stack([x1, x2]))
    return y, X, z


def simulate(scenario):
    """Run many regressions and summarise the estimate of beta on x1."""
    rng = np.random.default_rng(SEED)
    betas, ses, dws, covered = [], [], [], 0

    for _ in range(REPS):
        y, X, z = make_data(scenario, rng)

        if scenario.endswith("2SLS"):
            # x1 (column 1) is endogenous; the constant and x2 are not
            fit = IV2SLS(y, X[:, [0, 2]], X[:, 1], z).fit(
                cov_type="unadjusted", debiased=True)
            b, se = fit.params.iloc[-1], fit.std_errors.iloc[-1]
        else:
            model = sm.OLS(y, X)
            if scenario.endswith("robust SE"):
                fit = model.fit(cov_type="HC3")
            elif scenario.endswith("Newey-West"):
                fit = model.fit(cov_type="HAC", cov_kwds={"maxlags": 4})
            else:
                fit = model.fit()
            b, se = fit.params[1], fit.bse[1]

        if scenario in ("Baseline", "Autocorrelation"):
            dws.append(durbin_watson(fit.resid))

        low, high = b - 1.97 * se, b + 1.97 * se   # 95% interval
        betas.append(b)
        ses.append(se)
        covered += low <= BETA <= high

    return {
        "betas": np.array(betas),
        "dws": np.array(dws),
        "mean": np.mean(betas),
        "true_sd": np.std(betas, ddof=1),
        "avg_se": np.mean(ses),
        "coverage": 100 * covered / REPS,
    }


scenarios = [
    "Baseline",
    "Heteroskedasticity",
    "Heteroskedasticity + robust SE",
    "Omitted variable",
    "Multicollinearity",
    "Autocorrelation",
    "Autocorrelation + Newey-West",
    "Endogeneity",
    "Endogeneity + 2SLS",
]
results = {s: simulate(s) for s in scenarios}

print(f"True beta = {BETA}\n")
print(f"{'Scenario':<32}{'Mean b':>8}{'True SD':>9}{'Avg SE':>8}{'Coverage':>10}")
for name, r in results.items():
    print(f"{name:<32}{r['mean']:>8.3f}{r['true_sd']:>9.3f}"
          f"{r['avg_se']:>8.3f}{r['coverage']:>9.1f}%")

# Durbin-Watson: about 2 means no first-order autocorrelation.
# 1.748 and 1.789 are the 5% bounds for n = 200 with two regressors.
print("\nDurbin-Watson")
for name in ["Baseline", "Autocorrelation"]:
    d = results[name]["dws"]
    print(f"{name:<32}mean {d.mean():.2f}   "
          f"rejects (d < 1.748): {100 * np.mean(d < 1.748):.1f}%   "
          f"inconclusive: {100 * np.mean((d >= 1.748) & (d <= 1.789)):.1f}%")

# Robust SEs don't change the estimates, so that scenario gets no histogram
plots = [s for s in scenarios if "robust" not in s and "Newey" not in s]
fig, axes = plt.subplots(2, 4, figsize=(17, 7), sharex=True)
for ax, name in zip(axes.flat, plots):
    ax.hist(results[name]["betas"], bins=40, color="steelblue")
    ax.axvline(BETA, color="crimson", linewidth=2, label="True beta")
    ax.set_title(name)
    ax.set_xlabel("Estimated beta on x1")
axes[0, 0].legend()
axes.flat[-1].axis("off")   # hide the empty eighth space
fig.tight_layout()
fig.savefig("sampling_distributions.png", dpi=150)
