"""Frivilliga kontroller. Kör python kontroll.py efter att ha lagt kursfilerna i samma mapp."""

from pathlib import Path
import hashlib

import numpy as np
import polars as pl
import evaluation as ev
import strategy as model

DATE = ev.DATE


def net(positions, prices, cost=-0.02):
    """Hämta utvärderarens resultat per dag inklusive avgifter."""
    report = ev.calc_key_figures(positions, prices, costs=cost, key_figures=["returns"])
    return report["returns"].drop_nulls()


def sharpe(y):
    """Samma årsberäkning som i kursen. y kan också innehålla flera simuleringar."""
    return np.sqrt(260) * y.mean(axis=-1) / y.std(axis=-1, ddof=1)


def bootstrap(y, days=21, trials=10_000):
    """Dra hela block av dagsresultat för att behålla en del av tidsberoendet."""
    rng = np.random.default_rng(42)
    length = len(y)
    blocks = (length + days - 1) // days
    samples = []
    for first in range(0, trials, 250):
        size = min(250, trials - first)
        starts = rng.integers(length, size=(size, blocks, 1))
        index = (starts + np.arange(days)) % length
        paths = y[index.reshape(size, -1)[:, :length]]
        samples.extend(sharpe(paths))
    return np.quantile(samples, [0.025, 0.975])


def describe(label, positions, prices, largest):
    scores = ev.calc_key_figures(positions, prices)
    daily = net(positions, prices)
    y = daily["returns"].to_numpy()
    np.testing.assert_allclose(sharpe(y), scores["sharpe"])
    expensive = net(positions, prices, cost=-0.04)["returns"].to_numpy()
    part = net(positions.select(DATE, largest), prices)["returns"].to_numpy()
    print(f"\n{label} ({len(y)} utvärderade dagar)")
    for field in ("sharpe", "adjusted_sharpe", "sharpe_1d_lag"):
        print(f"  {field:24s} {scores[field]:7.4f}")
    print(f"  Dubbla avgifter           {sharpe(expensive):7.4f}")
    print(f"  Nettovinst från {largest}     {part.sum():10.2f} av totalt {y.sum():.2f}")
    print(f"  Utan bästa dagen          {sharpe(np.delete(y, y.argmax())):7.4f}")
    print("  Mittersta 95 % vid omdragning av 21-dagarsblock", bootstrap(y).round(3))
    for year in sorted(daily[DATE].dt.year().unique()):
        sub = daily.filter(pl.col(DATE).dt.year() == year)["returns"].to_numpy()
        print(f"  {year}                      {sharpe(sub):7.4f}")
    return daily


def causal_checks(prices, positions):
    """Testa att kortare historik eller ändrade framtida priser ger samma äldre beslut."""
    names = sorted(prices.drop(DATE).columns)
    assert prices.columns == positions.columns
    assert prices[DATE].equals(positions[DATE])
    q = positions.select(names).to_numpy()
    assert np.isfinite(q).all()
    weights = np.abs(q * prices.select(names).to_numpy()) / model.CAPITAL
    assert weights.max() <= 0.25 + 1e-10
    assert weights.sum(axis=1).max() <= 1 + 1e-10
    rng = np.random.default_rng(7)
    for count in (63, 126, 127, 252, len(prices) // 2, len(prices) - 63):
        prefix = model.my_strategy(prices.head(count)).select(names).to_numpy()
        np.testing.assert_allclose(prefix, q[:count], rtol=1e-10, atol=1e-10)
    split = len(prices) // 2
    altered = prices.with_columns([
        (pl.col(name) * pl.Series(np.r_[np.ones(split), np.exp(
            rng.normal(0, 0.1, size=len(prices) - split))])).alias(name)
        for name in names
    ])
    before = model.my_strategy(altered).head(split).select(names).to_numpy()
    np.testing.assert_allclose(before, q[:split], rtol=1e-10, atol=1e-10)
    print("Kontroller av datum, beloppsgränser och framtida priser godkända.")


def check_seeds(train, full, start):
    """Kontrollera Monte Carlo-brus. Behåll modellens ursprungliga frö oavsett resultat."""
    original = model.SEED
    results = []
    try:
        for seed in range(5):
            model.SEED = seed
            q = model.my_strategy(full)
            train_y = net(q.head(len(train)), train)["returns"].to_numpy()
            val_y = net(q.filter(pl.col(DATE) >= start), full)["returns"].to_numpy()
            results.append([sharpe(train_y), sharpe(val_y)])
    finally:
        model.SEED = original
    print("\nSlumpfrön 0–4, lägsta och högsta Sharpe")
    for label, scores in zip(("Träning", "Validering"), np.array(results).T):
        print(f"  {label} {scores.min():.4f} till {scores.max():.4f}")


def main():
    #print("SHA-256 för strategin", hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest())
    train = model.load_prices("train.csv")
    val = model.load_prices("open_validation.csv")
    full = pl.concat([train, val])
    start = val[DATE][0]
    train_q = model.my_strategy(train)
    all_q = model.my_strategy(full)
    val_q = all_q.filter(pl.col(DATE) >= start)
    causal_checks(train, train_q)
    np.testing.assert_allclose(train_q.drop(DATE).to_numpy(),
                               all_q.head(len(train)).drop(DATE).to_numpy(), atol=1e-10)

    # Välj största innehavet efter sammanlagt absolut belopp i träningsfilen.
    assets = sorted(train.drop(DATE).columns)
    amount = np.abs(train_q.select(assets).to_numpy() * train.select(assets).to_numpy())
    largest = assets[amount.sum(axis=0).argmax()]
    print("Störst sammanlagt belopp under träningen", largest)
    training = describe("Träning", train_q, train, largest)
    describe("Öppen validering", val_q, full, largest)
    for first, last in ((2015, 2020), (2021, 2022)):
        daily = training.filter(pl.col(DATE).dt.year().is_between(first, last))
        print(f"Sharpe {first}–{last}   {sharpe(daily['returns'].to_numpy()):.4f}")

    # Räkna om hela modellen, även signalerna för alla övriga tillgångar.
    reduced = full.drop(largest)
    alternate = model.my_strategy(reduced)
    print(f"\nOm modellen aldrig hade fått se {largest}")
    for label, q, p in (("Träning", alternate.head(len(train)), train.drop(largest)),
                        ("Validering", alternate.filter(pl.col(DATE) >= start), reduced)):
        print(label, round(ev.calc_key_figures(q, p, key_figures=["sharpe"])["sharpe"], 4))
    check_seeds(train, full, start)


if __name__ == "__main__":
    main()

