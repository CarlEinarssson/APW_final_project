"""APW Algo Trading Hackathon. Kör med python strategy.py från projektmappen."""

import numpy as np
import polars as pl

import evaluation as ev

DATE = ev.DATE


def load_prices(path: str) -> pl.DataFrame:
    """Gör om kursens CSV till en rad per dag och ett stängningspris per tillgång."""
    bars = pl.read_csv(path, try_parse_dates=True)
    prices = bars.pivot(on="asset", index="date", values="close").rename({"date": DATE})
    return prices.with_columns(pl.col(DATE).cast(pl.Date)).sort(DATE)


def my_strategy(prices: pl.DataFrame) -> pl.DataFrame:
    """Beräkna önskat antal enheter per dag. Kursens utvärderare sköter fördröjningen."""
    capital = 100_000.0  # Fast räknebelopp för att omvandla vikter till antal enheter.
    risk_days = 63       # Ungefär tre månaders dagliga prisförändringar.
    month = 21           # Antal handelsdagar i en ungefärlig månad.
    simulations = 1_000

    prices = prices.sort(DATE)
    assets = sorted(c for c in prices.columns if c != DATE)
    close = prices.select(assets).to_numpy().astype(float)
    # Logaritmen gör att vi kan summera flera månaders avkastning.
    log_price = np.log(np.where(np.isfinite(close) & (close > 0), close, np.nan))
    daily = np.diff(log_price, axis=0)  # log(P_idag / P_igår) för varje tillgång.
    targets = np.zeros_like(close)

    # Samma slumpdragningar varje körning. Vi återanvänder dem när fönstret flyttas
    # så att ny slump i sig inte ger onödiga köp och försäljningar.
    rng = np.random.default_rng(42)
    draws = {}

    # Innan vi har 63 dagsförändringar ligger pengarna kvar i kassan.
    for t in range(risk_days, len(close)):
        # daily[t-1] är den senaste kända avkastningen på dag t.
        vol = daily[t - risk_days:t].std(axis=0, ddof=1)
        months = min(12, t // month)
        ends = t - month * np.arange(months)
        monthly = log_price[ends] - log_price[ends - month]

        # Hoppa över tillgångar som saknar nödvändiga priser eller har stått still.
        valid = np.isfinite(vol) & (vol > 0) & np.isfinite(monthly).all(axis=0)
        if not valid.any():
            continue
        risk = np.maximum(vol[valid], 0.001)  # Golv för extremt små riskestimat.

        # Grundvikter. Dubbelt så stora svängningar ger hälften så stor vikt.
        inverse_risk = 1.0 / risk
        base = inverse_risk / inverse_risk.sum()

        # Monte Carlo. Dra historiska månader med återläggning. En rad som
        # [2, 0, 1] tar med första månaden två gånger och tredje en gång.
        # Samma månader dras för alla tillgångar så att samvariationen bevaras.
        if months not in draws:
            probabilities = np.full(months, 1.0 / months)
            draws[months] = rng.multinomial(months, probabilities, size=simulations)
        simulated_returns = draws[months] @ monthly[:, valid]

        # Hur ofta har tillgången positiv avkastning och hamnar bland de fem
        # bästa efter att vi delat avkastningen med dess dagliga risk?
        scores = simulated_returns / risk
        top = min(5, len(risk))
        threshold = np.sort(scores, axis=1)[:, -top]
        wins = (scores > 0) & (scores >= threshold[:, None])
        frequency = wins.mean(axis=0)

        # Hälften följer grundvikterna. I den andra halvan får återkommande
        # vinnare mer vikt. Saknas vinnare stannar den halvan i kassan.
        tilt = base * frequency
        if tilt.sum() > 0:
            tilt /= tilt.sum()
        # Max 25 % per tillgång i dagens mål. Överskottet stannar i kassan.
        weights = np.minimum(0.5 * base + 0.5 * tilt, 0.25)
        targets[t, valid] = capital * weights / close[t, valid]

    # Sprid omviktningen över fem dagar. Vi tar med dagens mål och de fyra
    # föregående målen, i antal enheter. Då spelar en enskild köpdag mindre roll.
    positions = pl.DataFrame(targets, schema=assets, orient="row").select(
        pl.all().rolling_mean(window_size=5, min_samples=1)
    )
    return prices.select(DATE).hstack(positions).select(prices.columns)


if __name__ == "__main__":
    train = load_prices("train.csv")
    val = load_prices("open_validation.csv")
    full = pl.concat([train, val])
    val_start = val[DATE][0]

    print("Train:", ev.calc_key_figures(my_strategy(train), train))

    # Använd tidigare priser som historik och räkna poäng bara på valideringsdelen.
    val_positions = my_strategy(full).filter(pl.col(DATE) >= val_start)
    print("Open validation:", ev.calc_key_figures(val_positions, full))
