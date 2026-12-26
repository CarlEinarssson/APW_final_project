"""Testskript. Bara train.csv, 2023 används inte. Kräver scikit-learn."""
from pathlib import Path
import numpy as np, polars as pl, sys, warnings
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression, Ridge
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import evaluation as ev, strategy as s
p = s.load_prices(str(ROOT / "train.csv"))
D = p.columns[0]; cols = p.columns[1:]
P = p.select(cols).to_numpy().astype(float); T, N = P.shape
P = pl.DataFrame(P).fill_nan(None).fill_null(strategy="forward").to_numpy()
d = np.nan_to_num(np.diff(P, axis=0, prepend=P[:1]))
year = p[D].dt.year().to_numpy()
def roll(a, n, f=np.mean): return np.array([f(a[max(0, t-n+1):t+1], axis=0) for t in range(len(a))])
def ewm(a, h):
    o = np.array(a, float); k = 1 - 0.5**(1/h)
    for t in range(1, len(o)): o[t] = o[t-1] + k*(a[t]-o[t-1])
    return o
vol = roll(d, 60, np.std); vol[vol <= 0] = np.nan
z = np.nan_to_num(d/vol); z = np.clip(z, -8, 8)
base = s.my_strategy(p).select(cols).to_numpy()
def score(q, a, b):
    m = pl.Series((year >= a) & (year <= b))
    f = pl.DataFrame({D: p[D], **{c: q[:, i] for i, c in enumerate(cols)}})
    return ev.calc_key_figures(f.filter(m), p.filter(m), key_figures=["adjusted_sharpe"])["adjusted_sharpe"]
per = [(2015, 2020), (2021, 2022)]
B = [score(base, *x) for x in per]
print(f"nuvarande {B[0]:.2f} | {B[1]:.2f}")
def daily(q): return (np.vstack([np.zeros((3, N)), q[:-3]])*d).sum(1)
def norm(q): return q * daily(base)[year <= 2020].std() / (daily(q)[year <= 2020].std() + 1e-12)
res = []
def report(name, q):
    v = [score(q, *x) for x in per]
    res.append((min(v[0]-B[0], v[1]-B[1]), name, v))
def overlay(name, sig):
    q = norm(np.nan_to_num(sig/vol))
    alone = [score(q, *x) for x in per]
    print(f"{name:26s} ensam {alone[0]:5.2f} | {alone[1]:5.2f}")
    for w in (0.25, 0.5): report(f"{name} +{int(w*100)}%", (1-w)*base + w*q)
def rsum(n): return roll(z, n, np.sum)/np.sqrt(n)
for n in (20, 60, 120, 250): overlay(f"trendfolj {n}", np.tanh(rsum(n)))
for n in (20, 120):
    m = rsum(n); overlay(f"tvarsnittsmomentum {n}", m - m.mean(1, keepdims=True))
for n in (1, 3, 10): overlay(f"kort rekyl {n}", -np.tanh(rsum(n)))
for n in (20, 100):
    hi, lo = roll(P, n, np.max), roll(P, n, np.min)
    overlay(f"utbrott {n}", np.nan_to_num(2*(P-lo)/(hi-lo+1e-12)-1))
for a, b in ((5, 20), (10, 60)): overlay(f"EWMA-kors {a}/{b}", np.tanh(np.nan_to_num((ewm(P, a)-ewm(P, b))/vol)/3))
for n in (20, 120):  # sannolikhet för uppgång, Beta-krympt mot 50 %
    pr = (roll((z > 0).astype(float), n, np.sum)+10)/(n+20); overlay(f"bayes uppgangsandel {n}", (pr-.5)*np.sqrt(n))
overlay("z-rekyl 20d", -np.nan_to_num((P-roll(P, 20))/roll(P, 20, np.std))/2)
overlay("riskparitet lang", np.ones((T, N)))
X = np.stack([rsum(n) for n in (1, 5, 20, 60)], axis=2)
for kind in ("logistisk", "leadlag ridge"):
    pred = np.zeros((T, N))
    y = np.zeros((T, N)); y[:-3] = z[3:]
    for Y in range(2016, 2023):
        st = int(np.argmax(year == Y)); te = year == Y
        for i in range(N):
            if kind == "logistisk":
                lab = (y[:st-3] > 0).reshape(-1)
                m = LogisticRegression(C=.01).fit(X[:st-3].reshape(-1, 4), lab)
                pred[te] = m.predict_proba(X[te].reshape(-1, 4))[:, 1].reshape(te.sum(), N) - .5
                break
            m = Ridge(alpha=500).fit(z[:st-3], y[:st-3, i]); pred[te, i] = m.predict(z[te])
    overlay(kind, np.tanh(pred/(pred[year >= 2016].std()+1e-12)))
# regler ovanpå nuvarande strategi
mv = ewm(np.abs(z).mean(1), 10); med = roll(mv, 500, np.median)
for k in (1.2, 1.5):
    for c in (0.5, 0.0): report(f"krisbroms >{k}x till {c}", base*np.where(mv > k*med, c, 1)[:, None])
pnl = daily(base)
for n in (20, 60, 120):
    r_ = roll(pnl, n, np.sum); report(f"halvera efter forlust {n}d", base*np.where(r_ < 0, .5, 1)[:, None])
for h in (20, 60):
    v = np.sqrt(ewm(pnl**2, h)); t = np.nan_to_num(roll(v, 500, np.median)/(v+1e-12), nan=1)
    report(f"risksikte {h}d", base*np.clip(t, .5, 1.5)[:, None])
for h in (2, 5): report(f"utjamning {h}d", ewm(base, h))
for c in (2, 3, 4):
    g = np.abs(base*vol); cap = roll(np.nan_to_num(g).sum(1), 250)*c/10
    report(f"risktak per tillgang {c}", np.nan_to_num(np.sign(base)*np.minimum(g, cap[:, None])/vol))
res.sort(reverse=True)
ok = [r for r in res if r[0] >= .10]
print(f"\n{len(res)} varianter, {len(ok)} klarar kravet. Narmast:")
for m, n, v in res[:8]: print(f"  {n:30s} {v[0]:5.2f} | {v[1]:5.2f}  (sämsta förändring {m:+.2f})")
