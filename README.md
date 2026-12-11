
## Historical baseline: Koza (1992) GP on Kepler's third law

A small re-run of Koza's genetic programming experiment with gplearn.
It tries to rediscover Kepler's third law (P ∝ a^(3/2)).

```bash
uv sync
uv run python src/historical/gp_kepler_test.py
```

- Data: PMLB `first_principles_kepler` (6 planets, a in AU, P in days) at `data/first_principles_kepler.tsv.gz`.
  Fetched from the GitHub LFS media link, since `pmlb.fetch_data` does not include it.
- Sanity check: synthetic data, P = sqrt(a^3) with 1% noise, 50 points (written to `data/synthetic_kepler.csv`).
- Each dataset runs in raw units and in log space (log P vs log a), with seeds 0–4.
- Recovery check (SymPy): raw counts if the expression simplifies to c·a^(3/2).
  Log counts if it is linear in log a with slope 1.5 ± 2%.
- Output: `results/historical_test.csv`.
