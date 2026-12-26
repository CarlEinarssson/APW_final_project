"""Testskript. Bara train.csv, 2023 används inte. Kräver scikit-learn."""
from pathlib import Path
import numpy as np, polars as pl, sys
from sklearn.tree import DecisionTreeRegressor
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import evaluation as ev, strategy as s
p = s.load_prices(str(ROOT / "train.csv"))
cols = p.columns[1:]
x = np.log(p.select(cols).to_numpy().astype(float))
r = np.diff(x, axis=0, prepend=x[:1]); r = np.nan_to_num(r)
T, N = r.shape
def roll(a, n, f): return np.array([f(a[max(0, t-n+1):t+1], axis=0) for t in range(T)])
vol = roll(r, 60, np.std) + 1e-12
F = np.stack([roll(r, n, np.sum)/(np.sqrt(n)*vol) for n in (1, 5, 20, 60, 250)] + [roll(r, 10, np.std)/vol], axis=2)
F = np.nan_to_num(F)
P = p.select(cols).to_numpy().astype(float); d = np.diff(P, axis=0, prepend=P[:1])
dvol = roll(d, 60, np.std) + 1e-12
y = np.full((T, N), np.nan); y[:-3] = d[3:]/dvol[:-3]   # dated t, traded t+2, earns t+3
year = p[p.columns[0]].dt.year().to_numpy()
base = s.my_strategy(p).select(cols).to_numpy()
def frame(q): return pl.DataFrame({p.columns[0]: p[p.columns[0]], **{c: q[:, i] for i, c in enumerate(cols)}})
def score(q, a, b):
    m = (year >= a) & (year <= b)
    k = ev.calc_key_figures(frame(q).filter(pl.Series(m)), p.filter(pl.Series(m)), key_figures=["adjusted_sharpe", "sharpe"])
    return f"adj {k['adjusted_sharpe']:6.2f} S {k['sharpe']:5.2f}"
def show(n, q): print(f"{n:28s} 2016-20 {score(q,2016,2020)} | 2021-22 {score(q,2021,2022)}")
show("nuvarande", base)
for depth in (2, 3, 4):
  for leaf in (200, 1000):
    pred = np.zeros((T, N))
    for Y in range(2016, 2023):
        start = int(np.argmax(year == Y))
        m = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=0)
        m.fit(F[:start-3].reshape(-1, F.shape[2]), np.clip(y[:start-3], -4, 4).ravel())
        idx = year == Y
        pred[idx] = m.predict(F[idx].reshape(-1, F.shape[2])).reshape(idx.sum(), N)
    pos = np.tanh(pred / (pred[year >= 2016].std() + 1e-12)) / dvol
    pos[year < 2016] = 0
    risk = lambda q: (q*d)[year >= 2016].sum(1).std()   # bara skalning
    pos *= risk(np.roll(base, 3, axis=0)) / risk(np.roll(pos, 3, axis=0))
    show(f"trad d={depth} blad={leaf}", pos)
    show(f"  halva träd halva vår", (pos + base) / 2)
    show(f"  vår, filtrerad av träd", np.where(np.sign(base) == np.sign(pred), base, base * 0.5))
