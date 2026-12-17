# Structure search report

Seed 7. 60 rows. 7 candidates fitted, stopped by `converged`. Objective: heldout_ll (3 folds), higher is better.

## Warnings

- Candidate 6 (Keyed(group_field=color, groups=3, key=comps, Mixture(k=4, Composite))) could not be scored and is not on the leaderboard: group_key needs at least two levels

## Why this model

- Selected candidate 3, `Mixture(k=4, Composite)`: score -3.7256, 19 parameters.
- Candidate 4, `Mixture(k=8, Composite)`, has the highest score (-3.7000, 39 parameters). Candidate 3 is within one standard error (0.0404) of it and has fewer parameters, so the one-standard-error rule selected it.
- Step 0: started from `Mixture(k=4, Composite)` (score -3.8000).
- Step 1: `swap_family`, Swap 'amount' from Gaussian to LogGaussian. (diagnostic: field_diagnostics; field=amount; from=Gaussian; gain=0.7369; to=LogGaussian; z=14.91); score -3.7256, +0.0744 vs parent.
- Families changed from the starting schema: amount=LogGaussian.

## Leaderboard

| rank | id | structure | move | score | se | 95% CI | params | note |
|---|---|---|---|---|---|---|---|---|
| 1 | 4 | `Mixture(k=8, Composite)` | swap_family | -3.7000 | 0.0404 | [-3.8739, -3.5261] | 39 | within 1 se of top; families: amount=LogGaussian |
| 2 | 5 | `Mixture(k=6, Composite)` | change_k | -3.7100 | 0.0404 | [-3.8839, -3.5361] | 29 | within 1 se of top; families: amount=LogGaussian |
| 3 | 3 | `Mixture(k=4, Composite)` | swap_family | -3.7256 | 0.0404 | [-3.8995, -3.5517] | 19 | selected; families: amount=LogGaussian |
| 4 | 2 | `Mixture(k=8, Composite)` | root | -3.7900 | 0.0577 | [-4.0384, -3.5416] | 39 |  |
| 5 | 1 | `Mixture(k=4, Composite)` | root | -3.8000 | 0.0462 | [-3.9987, -3.6013] | 19 |  |
| 6 | 0 | `Composite` | root | -4.5000 | 0.0577 | [-4.7484, -4.2516] | 4 |  |

## Lineage

Each line is a candidate: the move that made it, the diagnostic that proposed the move, and the score change against its parent.

- **#0** `Composite` (root), score -4.5000
- **#1** `Mixture(k=4, Composite)` (root), score -3.8000 (on the selected path)
  - **#3** `Mixture(k=4, Composite)`, score -3.7256 (+0.0744 vs parent) **<- selected**
    - move `swap_family`: Swap 'amount' from Gaussian to LogGaussian.
    - trigger: diagnostic: field_diagnostics; field=amount; from=Gaussian; gain=0.7369; to=LogGaussian; z=14.91
    - skipped move `tree_edge`: fields are not integer coded
    - **#6** `Keyed(group_field=color, groups=3, key=comps, Mixture(k=4, Composite))`, not scored (group_key needs at least two levels)
      - move `keyed_sharing`: Share components across `color` groups.
      - trigger: diagnostic: component_health; group_divergence=0.245
- **#2** `Mixture(k=8, Composite)` (root), score -3.7900
  - **#4** `Mixture(k=8, Composite)`, score -3.7000 (+0.0900 vs parent)
    - move `swap_family`: Swap 'amount' from Gaussian to LogGaussian.
    - trigger: diagnostic: field_diagnostics; field=amount; from=Gaussian; gain=0.7369; to=LogGaussian; z=14.91
    - **#5** `Mixture(k=6, Composite)`, score -3.7100 (-0.0100 vs parent)
      - move `change_k`: Change K from 8 to 6.
      - trigger: diagnostic: component_health; duplicates=[[6, 7, 0.9822]]; empty=[2, 4]
