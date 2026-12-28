# APW_final_project
Final project for the advanced python workshops with LINC-stem

## Idea
For each asset we combine three signals: its own short-term move, the move of the whole group, and a Monte Carlo estimate of how often it ends up among the winners. Signals that have paid off after costs get more weight. Positions are then sized using the correlations between assets, with limits per asset, on total exposure and on risk.

The model runs nine times with different settings (short signal of 4, 5 or 7 days, group weight 1, 1.5 or 2) and we average the positions, so the result does not depend on one single setting.

## How we tested it
Settings were chosen on 2015-2022. `kontroll.py` checks that changing future prices does not change earlier positions.

| | Train 2015-2022 | Open validation 2023 |
|---|---|---|
| Sharpe | 1.92 | 2.11 |
| Adjusted Sharpe | 1.15 | 1.70 |

We had already looked at 2023 for earlier versions, so it is not a completely untouched test.

## When it might fail
- **One asset carries most of the result.** Without A11, Sharpe drops to 0.59 on train and -0.22 on 2023.
- **Little history.** Trading starts after 43 days, so the first months build on little data.
- **Many attempts.** We tried over 250 variants, so the numbers are probably optimistic.

## Run
Put `train.csv` and `open_validation.csv` in this folder (they are not in the repo), then:

    pip install polars numpy matplotlib
    python strategy.py
