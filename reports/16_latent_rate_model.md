# Week 5 follow-up: a simpler model with better quotes and tighter intervals

**For Simone:** A much simpler pricing formula now gives slightly more accurate quotes than our previous best model, and more realistic price ranges; most of the error that remains looks like variation our current data cannot explain.

**Recommendation:** replace `w4_mlp_tuned` with `w5_latent_rate` as the lead candidate for the Week 6 holdout, with the MLP, the recalibrated Ridge, and the mean and median baselines reported next to it.

## What changed

Agreed rates sit in a band of about 1 to 10 USD/mile. Loads booked far ahead pile up near the bottom, and urgent loads near the top. A straight line, or a symmetric interval, does not fit that shape.

After a logit transform of the rate within that band, the training data are close to linear in lead time and distance, with roughly constant, bell-shaped noise. So the model has three coefficients (intercept, lead time, distance) and two noise levels (Intermodal and everything else). The band limits come from the training minimum and maximum. The MLP has 785 parameters.

- **Missing lead time or distance** is averaged over its training distribution instead of being filled with one value.
- **Inputs outside the training range** are held at the edge, so the model cannot produce the negative rates the MLP and Ridge gave at 1,000 hours.
- **Intervals** come from the same model, with the level set by conformal calibration on training folds.

## Results

Lower is better except coverage, which should be near 90%. The Winkler score combines interval width with a penalty for misses.

| | Mean baseline | Median baseline | MLP | Recal. Ridge | Latent rate |
|---|---:|---:|---:|---:|---:|
| Expanding CV RMSE (train) | 2.4505 | 2.5319 | 1.7410 | 1.7208 | **1.7072** |
| Validation RMSE (n = 480) | 2.4586 | 2.5260 | 1.6900 | 1.6956 | **1.6687** |
| Validation MAE | 2.1049 | 2.0823 | 1.3817 | 1.3982 | **1.3563** |
| Validation R² | 0.000 | -0.056 | 0.527 | 0.524 | **0.539** |
| 90% interval coverage, validation | | | 92.1% | 92.3% | 91.2% |
| 90% interval Winkler score, validation | | | 6.351 | 6.297 | **6.097** |
| 90% interval Winkler score, train out-of-fold | | | 6.856 | 6.751 | **6.258** |

Quoting the model's median instead of its mean lowers validation MAE to 1.3056, at a small cost in RMSE (1.6764).

Paired bootstrap, latent rate minus the other model (negative favours latent rate):

| | vs MLP | vs recal. Ridge |
|---|---:|---:|
| RMSE, 5-fold out-of-fold (n = 1,920) | -0.042 [-0.060, -0.023] | -0.024 [-0.036, -0.011] |
| RMSE, expanding CV (n = 1,248) | -0.034 [-0.055, -0.013] | -0.014 [-0.029, +0.002] |
| RMSE, validation (n = 480) | -0.021 [-0.053, +0.008] | -0.027 [-0.054, -0.002] |
| Winkler 90%, validation | -0.253 [-0.458, -0.054] | -0.199 [-0.376, -0.030] |

The interval gain is clear on both splits. The point-quote gain is clear on training folds; on validation alone, the gain over the MLP is not conclusive. Against the Week 4 gate of a 0.030 RMSE gain, it passes versus the MLP on expanding CV (0.034). It misses that gate versus Ridge (0.014), where the case rests on the intervals and the smaller model.

![90% intervals: MLP and latent rate](figures/w5_05_latent_vs_mlp_intervals.png)

## Intermodal

| | MLP | Recal. Ridge | Latent rate |
|---|---:|---:|---:|
| RMSE, train out-of-fold (n = 90) | 2.215 | 2.187 | **2.155** |
| 90% coverage, train out-of-fold | 90.0% | 90.0% | 91.1% |
| RMSE, validation (n = 25) | 2.261 | **2.144** | 2.170 |
| 90% coverage, validation | 88.0% | 96.0% | 88.0% |

Intermodal is still the weakest segment, so the pricing-desk review in report 14 stays. With 25 validation loads, the differences between models there are not meaningful.

## How much room is left

- The fitted noise alone implies an RMSE of about 1.73 on training loads, and out-of-fold RMSE is 1.72. If the model form is right, the remaining error is noise given these inputs.
- Fitting boosted trees or a Ridge on the leftover errors, using all engineered features, made out-of-fold RMSE worse (1.737, 1.753 and 1.724 against 1.720).

Larger gains probably need new data, such as a posting timestamp, finer lane keys or a market tightness index.

## Limits

- Loads with no lead time get intervals that are too wide: 96% coverage out-of-fold (n = 154) and 100% on validation (n = 39).
- The validation split has been scored for many models during Weeks 2 to 5. Model form was chosen on training folds only, but the sealed Week 6 holdout is the cleaner test.
- The market-shock, missing-data and regional fairness tables in reports 14 and 15 describe the MLP and have not been re-run for this model.

## Reproduce

```bash
python -m src.evaluate_week5
python -m src.evaluate_week5_latent
python -m unittest tests/test_unit_week5_latent.py
```

`finance_settlement_code` and `carrier_bids_received` are not used, and the holdout was not opened.
