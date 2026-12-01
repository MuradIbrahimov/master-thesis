# Historical statsmodels random-start reproducibility

The original Stage 05 code records seeds 41, 67 and 103 and calls `numpy.random.seed` before each fit. The pinned statsmodels 0.15.0 implementation of `MarkovRegression.fit` accepts its own `rng` argument. When that argument is omitted, the search initializes a generator from operating-system entropy. The original Stage 05 code therefore records an intended seed and leaves the library's random search uncontrolled. [Statsmodels 0.15.0 API](https://www.statsmodels.org/stable/generated/statsmodels.tsa.regime_switching.markov_regression.MarkovRegression.fit.html)

Two executions of the original Brent M5 validation fit from the same archived inputs and nominal seeds returned log likelihoods `-8025.590620919734` and `-8025.590619970135`, with different per-start likelihoods. The recorded coefficients, paths and independent verification still identify the realized fits. The original random draws cannot be reconstructed from the archived seed labels alone.

The Stage 05 correction passes a local `numpy.random.RandomState(seed)` through the public statsmodels `rng` argument on new fits and callers that reuse that function. It retains the intended legacy random-number stream, search size, EM and optimizer settings, numerical screening and archived estimates. Fresh fits can differ from the historical realized estimates. Keep the published fits and scientific conclusions anchored to the protected data and output hashes.

Two post-correction Brent M5 validation fits in Python 3.12.14 repeated all three fit-attempt likelihoods and the retained parameter vector exactly. Both runs left the caller's global NumPy random state unchanged.

The Stage 03 corrections, Stage 07 Oil GPR, Stage 11A OVX and Stage 12 regime scripts also use `search_reps` with NumPy's global seed, as do the Stage 03 and 04 notebooks. Their executed results are preserved. Extending the correction to those standalone paths requires checking their refitted models and downstream tables before substituting any published result. [Numerical verification](VERIFICATION.md) · [Baseline artifacts](baseline-artifacts.csv)
