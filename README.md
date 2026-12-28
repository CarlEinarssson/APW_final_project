# APW_final_project
Final project for the advanced python workshops with LINC-stem

## Run
Put `train.csv` and `open_validation.csv` in this folder (they are not in the repo), then:

    pip install polars numpy matplotlib
    python strategy.py

## Our workflow

We started with a long-only strategy that used Monte Carlo simulations to identify assets that frequently ranked among the winners. Using data from 2015–2020, we explored whether short-term momentum and a group-wide signal improved the strategy. We used 2021–2022 to compare finalists, including versions with and without short positions.

Across the project, we tested more than 250 variants, including trend and reversal signals, GARCH, decision trees, and logistic regression. In later experiments, we set the acceptance criterion in advance: a change had to improve adjusted Sharpe in both training subperiods. A skewness signal came closest but fell short of the required 0.10 improvement.

We selected the final settings using 2015–2022 and evaluated them on 2023 using earlier prices as history. We had already seen the 2023 results for earlier versions, so the hidden competition period is the only untouched test.

## How the model works

The strategy combines three signals for each asset: its own recent price movement, the movement of the group as a whole, and a Monte Carlo score. The model tracks how well the asset and group signals have worked for each asset after simulated trading costs and gives more weight to signals that have performed better.

The Monte Carlo component resamples historical 21-trading-day blocks to generate 1,000 simulated histories. It measures how often each asset earns a positive return and ranks among the top five after adjusting for volatility. Each simulation uses the same blocks for all assets to preserve how they move together.

The strategy uses estimated volatility and correlations to size long and short positions. It caps absolute exposure at 25% of reference capital per asset and 100% in total, caps estimated daily portfolio volatility at 0.5% of reference capital, and reduces exposure further when volatility rises across the group.

The final model averages the positions from nine variants, combining momentum windows of 4, 5, and 7 trading days with group-signal weights of 1, 1.5, and 2. It can start taking positions after 43 daily returns. Each decision uses only data available through that day, and the course evaluator applies the trading delay.

## Results and limitations

| Model | Training adjusted Sharpe (2015–2022) | Open validation adjusted Sharpe (2023, with prior history) |
|---|---:|---:|
| Initial hybrid model | −0.81 | 1.44 |
| Final model | 1.15 | 1.70 |

We had already looked at 2023 for earlier versions, so it is not a completely untouched test.

## When it might fail
- **One asset carries most of the result.** Without A11, Sharpe drops to 0.59 on train and -0.22 on 2023.
- **Little history.** Trading starts after 43 days, so the first months build on little data.
- **Many attempts.** We tried over 250 variants, so the numbers are probably optimistic.

