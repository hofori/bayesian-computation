# Bayesian computation: multimodal sampling

Independent educational implementation of random-walk Metropolis–Hastings and parallel tempering for a symmetric Gaussian mixture, motivated by topics in the older [MonteCarlo collection](https://github.com/aries-source/MonteCarlo), whose authorship is unverified. No third-party code republished.

![Trace and density comparison](results/chains.png)

The target is an equal mixture of N(−d/2, 1) and N(d/2, 1); its mean is zero and positive probability is 1/2. Use symmetric Gaussian proposals and the Metropolis ratio at inverse temperature beta. For beta=(1, 0.5, 0.25, 0.125), alternate adjacent swaps with log acceptance ratio (beta_i − beta_j)(log pi(x_j) − log pi(x_i)). Retain the cold chain only. Report mode occupancy, sign crossings, acceptance diagnostics in the API and proposal counts.

```sh
pip install -r requirements.txt
python samplers.py
python -m pytest -q
streamlit run app.py
```

Same-iteration comparison, **not** same computational cost: parallel tempering performs four times the local proposals. Mode occupancy and crossings are rough diagnostics, not proofs of convergence. Multiple seeds, ESS and equal-cost comparisons are appropriate extensions.

References: [Hastings (1970)](https://doi.org/10.1093/biomet/57.1.97); [Earl and Deem (2005)](https://doi.org/10.1039/B509983H). [Zhang et al. (2020)](https://arxiv.org/abs/1902.03932) and the older [csgmcmc](https://github.com/aries-source/csgmcmc) repository are third-party reference work; this is not a cSG-MCMC reproduction.

## Reproduced result

For d=8 and 12,000 iterations (2,000 burn-in), the right-mode fractions were 0.2049 and 0.4849 for random-walk and parallel tempering respectively, versus the exact value 0.5. They used 12,000 and 48,000 proposal evaluations, respectively. These are illustrative single-seed results, not a cost-matched comparison. See `results/diagnostics.csv`.
