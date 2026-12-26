"""Hackathon. Kör python strategy.py från mappen med kursens filer.

Grunden är hybridmodellen i CARL.ipynb (celler 7-8). Tävlingen mäter justerad
Sharpe, som straffar enstaka extrema dagar. Därför räknas modellen nio gånger
med olika inställningar och positionerna medelvärdesbildas:

- kortsignalen tittar på 4, 5 eller 7 dagar (tidigare 2)
- gruppens rörelse får vikten 1, 1.5 eller 2 (tidigare 0.5)

Värdena är valda på 2015-2022, mitt i ett område där grannvärdena ger liknande
resultat. 2023 användes inte för valet.

Modellen börjar handla efter 43 dagar (tidigare 126), så att den inte står still
om den körs på data utan lång historik.
"""

import numpy as np
import polars as pl
import evaluation as ev

DATE = ev.DATE
CAPITAL = 100_000.0   # Räknebelopp för att omvandla andelar till antal enheter.
SEED = 42
FAST_DAYS = (4, 5, 7)            # Längd på den korta signalen.
GROUP_WEIGHTS = (1.0, 1.5, 2.0)  # Vikt på hela gruppens rörelse.


def load_prices(path: str) -> pl.DataFrame:
    """En rad per datum, en kolumn med stängningspriser per tillgång."""
    bars = pl.read_csv(path, try_parse_dates=True)
    prices = bars.pivot(on="asset", index="date", values="close").rename({"date": DATE})
    return prices.with_columns(pl.col(DATE).cast(pl.Date)).sort(DATE)


def monte_carlo(log_prices, vol, draws):
    """I hur många simulerade historiker hamnar tillgången bland vinnarna?"""
    t = len(log_prices) - 1
    months = min(12, t // 21)
    ends = t - 21 * np.arange(months)
    blocks = log_prices[ends] - log_prices[ends - 21]
    # En rad i draws anger hur många gånger varje månad valdes i ett försök.
    # Samma dragning för alla tillgångar bevarar deras inbördes samband.
    scores = (draws[months] @ blocks) / vol
    top = min(5, len(vol))
    cutoff = np.partition(scores, -top, axis=1)[:, -top, None]
    return ((scores > 0) & (scores >= cutoff)).mean(axis=0)


def normalize(values):
    """Behåll tidigare lönsamma samband och skala vektorn till längd ett."""
    positive = np.maximum(values, 0.0)
    return positive / max(np.linalg.norm(positive), 1e-12)


def risk_mix(corr, score):
    """Minimera 0.5 x^T R x - score^T x utan att gå emot signalens riktning."""
    # För en negativ signal vänds axeln så att den nya variabeln är positiv.
    direction = np.sign(score)
    matrix = corr * np.outer(direction, direction)
    # En tillgång med noll poäng ska ha noll i position.
    np.fill_diagonal(matrix, 1.0)
    strength = np.abs(score)
    x = np.linalg.solve(matrix, strength)
    if np.any(x < 0):
        # Ett gradientsteg följt av projektion på x >= 0. Upprepa till konvergens.
        step = 1.0 / np.linalg.eigvalsh(matrix)[-1]
        x = np.maximum(x, 0)
        for _ in range(150):
            new = np.maximum(0.0, x + step * (strength - matrix @ x))
            if np.max(np.abs(new - x)) < 1e-10:
                x = new
                break
            x = new
    return direction * x


def one_variant(prices: pl.DataFrame, fast: int, group_weight: float) -> pl.DataFrame:
    """Positioner för en inställning av modellen."""
    prices = prices.sort(DATE)
    assets = sorted(prices.drop(DATE).columns)
    close = prices.select(assets).to_numpy().astype(float)
    logp = np.log(np.where(np.isfinite(close) & (close > 0), close, np.nan))
    returns = np.diff(logp, axis=0)
    change = np.diff(close, axis=0)
    result = np.zeros_like(close)

    # Förberäkna 1 000 historiker per fönsterlängd med ett fast slumpfrö.
    rng = np.random.default_rng(SEED)
    draws = {k: rng.multinomial(k, np.full(k, 1 / k), size=1_000).astype(float)
             for k in range(1, 13)}

    # Två provstrategier per tillgång testar om egna prisrörelser eller hela
    # gruppens rörelser har följts av fortsatt uppgång respektive nedgång.
    trial = np.zeros((len(close), 2, len(assets)))
    evidence = np.zeros((2, len(assets)))

    for t in range(22, len(close)):
        # returns[t-1] går från gårdagens pris till dagens. Ingen framtidsdata.
        history = returns[max(0, t - 252):t]
        valid = np.isfinite(history).all(axis=0) & (history[-63:].std(axis=0) > 0)
        if not valid.any():
            continue
        r = history[:, valid]
        price = close[t, valid]
        fast_vol = np.maximum(r[-21:].std(axis=0, ddof=1), 0.0005)
        slow_vol = np.maximum(r[-63:].std(axis=0, ddof=1), 0.001)

        # tanh begränsar signalen till intervallet mellan -1 och 1.
        own = np.tanh(r[-fast:].sum(axis=0) / (np.sqrt(fast) * fast_vol))
        market = np.tanh(2 * own.mean())
        trial[t, 0, valid] = own / (price * fast_vol)
        trial[t, 1, valid] = market / (price * fast_vol)

        # Dagens utfall av provbeslutet från t-2 är nu känt. Efterlikna
        # kursens kostnad med prisvariationerna fram till och med igår.
        unit_cost = 0.02 * change[max(0, t - 101):t - 1, valid].std(axis=0, ddof=1)
        old = trial[t - 2][:, valid]
        traded = np.abs(old - trial[t - 3][:, valid])
        profit = old * change[t - 1, valid] - traded * unit_cost
        # Begränsningen gäller ENBART inlärningen. Kursen räknar hela utfallet.
        evidence[:, valid] += np.clip(profit, -3, 3)
        if t < 43:
            continue

        # Ge större vikt åt samband som hittills fungerat efter kostnader.
        # Delningen med slow_vol ger lugnare tillgångar större inflytande.
        personal = normalize(evidence[0, valid] / slow_vol)
        common = normalize(evidence[1, valid])
        recent_prices = logp[max(0, t - 252):t + 1, valid]
        frequency = monte_carlo(recent_prices, slow_vol, draws)
        # Plus tillåter ett positivt innehav, minus en satsning på nedgång.
        # Monte Carlo får halv vikt jämfört med den egna korta trenden.
        score = personal * (own + 0.5 * frequency) + group_weight * common * market

        # Halvera uppmätta korrelationer mellan olika tillgångar för att
        # minska effekten av osäkra skattningar. Diagonalen förblir ett.
        observed = np.atleast_2d(np.corrcoef(r[-126:], rowvar=False))
        corr = 0.5 * (observed + np.eye(len(price)))
        x = risk_mix(corr, score)

        # Vid x = 1 motsvarar grundskalan 20 i beräknad daglig standardavvikelse.
        # Alla belopp räknas positivt i gränserna, även vid satsningar på nedgång.
        relative = x / fast_vol
        scale = 1.0 / max(
            5_000.0,                        # Grundskala 0,0002 av 100 000.
            np.abs(relative).sum(),         # Högst 100 % av kapitalet totalt.
            4 * np.abs(relative).max(),     # Högst 25 % av kapitalet per tillgång.
            np.sqrt(x @ corr @ x) / 0.005,  # Beräknad daglig risk högst 0,5 %.
        )

        # Minska alla innehav vid utbredd oro under den senaste månaden.
        normal = r.std(axis=0, ddof=1)
        recent = np.maximum(r[-21:].std(axis=0, ddof=1), 1e-8)
        throttle = min(1.0, np.median((normal / recent) ** 2))
        result[t, valid] = CAPITAL * scale * throttle * relative / price

    units = pl.DataFrame(result, schema=assets, orient="row")
    return prices.select(DATE).hstack(units).select(prices.columns)


def my_strategy(prices: pl.DataFrame) -> pl.DataFrame:
    """Beräkna dagens önskade antal enheter. Kursen lägger på handelsfördröjningen."""
    prices = prices.sort(DATE)
    assets = sorted(prices.drop(DATE).columns)
    variants = [one_variant(prices, fast, weight).select(assets).to_numpy()
                for fast in FAST_DAYS for weight in GROUP_WEIGHTS]
    units = pl.DataFrame(np.mean(variants, axis=0), schema=assets, orient="row")
    return prices.select(DATE).hstack(units).select(prices.columns)


if __name__ == "__main__":
    train = load_prices("train.csv")
    val = load_prices("open_validation.csv")
    full = pl.concat([train, val])
    print("Train:", ev.calc_key_figures(my_strategy(train), train))
    validation = my_strategy(full).filter(pl.col(DATE) >= val[DATE][0])
    print("Open validation:", ev.calc_key_figures(validation, full))

