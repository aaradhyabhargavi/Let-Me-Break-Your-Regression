# Let Me Break Your Regression

What actually goes wrong with OLS when something is off? Let's break one thing at a time and find out what happens :D

## Requirements
Before we begin, please install the following packages in Python 3:
- `numpy`: to simulate the data
- `matplotlib`: for the histograms
- `statsmodels`: for OLS, HC3, Newey-West and Durbin-Watson
- `linearmodels`: for 2SLS

## Run it
```
pip install numpy matplotlib statsmodels linearmodels
python let_me_break_your_regression.py
```
In Jupyter, use `%pip install` instead of `pip install`, then restart the kernel.

## The setup
The true model is `y = 1 + 2·x1 + 1.5·x2 + error`, with x1 and x2 correlated (0.6).
Each scenario draws 2,000 samples of 200 observations and runs OLS on each one. We track the estimate of the coefficient on x1, whose true value is **2**.

| Scenario | What changes |
|---|---|
| Baseline | Nothing |
| Heteroskedasticity | Error spread grows with x1 squared |
| Robust SE | Same data, HC3 standard errors |
| Omitted variable | x2 is left out of the regression |
| Multicollinearity | Correlation of x1 and x2 rises to 0.97 |
| Autocorrelation | x1 and the error both follow AR(1) with 0.7 |
| Newey-West | Same data, HAC standard errors (4 lags) |
| Endogeneity | A hidden factor drives both x1 and the error |
| 2SLS | Same design, x1 instrumented with z |

## Results
| Scenario | Mean estimate | True SD | Average SE | 95% CI coverage |
|---|---|---|---|---|
| Baseline | 2.011 | 0.173 | 0.178 | 95.5% |
| Heteroskedasticity | 2.021 | 0.328 | 0.173 | 71.0% |
| Heteroskedasticity + robust SE | 2.021 | 0.328 | 0.317 | 95.1% |
| Omitted variable | 2.910 | 0.161 | 0.165 | 0.1% |
| Multicollinearity | 2.016 | 0.572 | 0.586 | 95.3% |
| Autocorrelation | 2.004 | 0.269 | 0.177 | 79.9% |
| Autocorrelation + Newey-West | 2.004 | 0.269 | 0.221 | 88.9% |
| Endogeneity | 3.159 | 0.156 | 0.158 | 0.0% |
| Endogeneity + 2SLS | 1.982 | 0.243 | 0.241 | 95.2% |

### Detecting autocorrelation: Durbin-Watson
| Data | Mean DW | Samples below 1.748 |
|---|---|---|
| Baseline | 2.00 | 3.7% |
| Autocorrelation | 0.65 | 100% |

A value near 2 means no first-order autocorrelation, and well below 2 means positive autocorrelation. For 200 observations and two regressors, the 5% bounds are 1.748 and 1.789, and values between them are inconclusive. The test only checks first-order autocorrelation and is not valid with a lagged dependent variable (use Breusch-Godfrey then).

![Sampling Distributions](sampling_distributions.png)

## What this shows
- **Heteroskedasticity** leaves the estimate unbiased, but the usual standard errors are far too small, so we are overconfident. HC3 errors repair the inference.
- **Omitted variable bias** moves the estimate from 2 to about 2.9 (theory: 2 + 1.5 × 0.6 = 2.9). The standard errors look fine, which is what makes it dangerous.
- **Multicollinearity** (imperfect) causes no bias and the standard errors stay honest. They are just much larger, so estimates are imprecise.
- **Autocorrelation** causes no bias here because x1 is unrelated to the error, but the usual standard errors are too small. Newey-West helps a lot without fully fixing it in a sample of 200.
- **Endogeneity** biases OLS, and more data would not help. 2SLS centres the estimate near the truth at the cost of more spread. It only works because z is relevant and unrelated to the error, which we know here since we built it. With real data, the second condition has to be argued.

## Terms
- **True SD:** how much the estimate really varies across samples.
- **Average SE:** what the regression *claims* that variation is.
- **Coverage:** how often the 95% confidence interval contains the true value.


## Limitations
The data are simulated and the violations are deliberately strong, to make the effects easy to see.
