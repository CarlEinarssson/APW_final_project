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

g = np.nan_to_num(base*vol)                     # risk per tillgång
def back(r): return np.nan_to_num(r/vol)
own = np.vstack([np.zeros((3, N)), base[:-3]])*d   # känt vid dag t
# 1 låt tillgångar som förtjänat pengar få mer (meta-momentum)
for n in (120, 250, 500):
    m = roll(own, n, np.mean)/(roll(own, n, np.std)+1e-12)*np.sqrt(260)
    report(f"stäng av förlorare {n}d", base*np.where(m < 0, 0.25, 1))
    report(f"vikta efter egen sharpe {n}d", base*np.clip(1+m, .25, 2))
# 2 forma om positionerna
tot = roll(np.abs(g).mean(1), 250)[:, None]+1e-12
for e in (.5, .75, 1.25, 1.5):
    report(f"positionsstyrka ^{e}", back(np.sign(g)*(np.abs(g)/tot)**e))
for th in (.25, .5, 1.0):
    report(f"ignorera svaga <{th}", back(np.where(np.abs(g) < th*tot, 0, g)))
# 3 handla mindre
for band in (.25, .5, 1.0):
    h = np.zeros_like(g)
    for t in range(1, T):
        move = np.abs(g[t]-h[t-1]) > band*tot[t]
        h[t] = np.where(move, g[t], h[t-1])
    report(f"handelsband {band}", back(h))
# 4 marknadsneutralt och faktorer
for a in (.25, .5, 1.0): report(f"neutralisera netto {a}", back(g - a*g.mean(1, keepdims=True)))
for k in (1, 3):
    hedged = g.copy(); res_ = np.zeros_like(z)
    for t in range(260, T):
        if t % 20 == 0 or t == 260: V = np.linalg.svd(z[t-250:t+1], full_matrices=False)[2][:k]
        hedged[t] = g[t] - .5*V.T@(V@g[t]); res_[t] = z[t] - V.T@(V@z[t])
    report(f"halvera faktorrisk k={k}", back(hedged))
    for n in (3, 10):
        q = norm(back(-np.tanh(roll(res_, n, np.sum)/np.sqrt(n))))
        report(f"PCA-rekyl k={k} n={n} +25%", .75*base+.25*q)
# 5 kovariansbaserat risksikte och korrelationsläge
pv = np.ones(T); corr = np.zeros(T)
for t in range(60, T):
    C = np.cov(z[t-59:t+1].T); pv[t] = np.sqrt(max(g[t]@C@g[t], 1e-12))
    sd = np.sqrt(np.diag(C))+1e-12; corr[t] = (C/np.outer(sd, sd)).sum()/N**2
typ = roll(pv, 500, np.median)
for lo in (.5, .75):
    report(f"jämn portföljrisk, golv {lo}", base*np.clip(typ/pv, lo, 1.5)[:, None])
report("tak på portföljrisk", base*np.minimum(1, 1.5*typ/pv)[:, None])
report("broms vid hög korrelation", base*np.where(corr > roll(corr, 500, lambda a, axis: np.quantile(a, .85, axis=axis)), .5, 1)[:, None])
# 6 hopp, kalender, mönster
for c in (3, 4):
    jump = roll((np.abs(z) > c).astype(float), 5, np.max)
    report(f"halvera efter hopp >{c} std", base*np.where(jump > 0, .5, 1))
dom = p[D].dt.day().to_numpy(); wd = p[D].dt.weekday().to_numpy()
report("mer vid månadsskifte", base*np.where((dom >= 26) | (dom <= 4), 1.3, .85)[:, None])
for w in range(1, 6): report(f"halvera veckodag {w}", base*np.where(wd == w, .5, 1)[:, None])
for n in (20, 60):
    acc = roll(z, n, np.sum)/np.sqrt(n) - roll(z, 4*n, np.sum)/np.sqrt(4*n)
    report(f"acceleration {n} +25%", .75*base+.25*norm(back(np.tanh(acc))))
    sk = roll(z, 6*n, lambda a, axis: ((a-a.mean(axis))**3).mean(axis))
    report(f"skevhet {6*n}d +25%", .75*base+.25*norm(back(np.tanh(sk))))
# 7 liknande historiska lägen (närmaste grannar, bara bakåt)
F = np.stack([roll(z, n, np.sum)/np.sqrt(n) for n in (1, 5, 20)], axis=2); fut = np.zeros((T, N)); fut[:-3] = z[3:]
for k in (50, 200):
    pred = np.zeros((T, N))
    for t in range(260, T):
        for i in range(N):
            dist = ((F[:t-3, i]-F[t, i])**2).sum(1); pred[t, i] = fut[np.argpartition(dist, k)[:k], i].mean()
    report(f"närmaste grannar k={k} +25%", .75*base+.25*norm(back(np.tanh(pred*np.sqrt(k)/2))))

res.sort(reverse=True)
ok = [r for r in res if r[0] >= .10]
print(f"{len(res)} varianter, {len(ok)} klarar kravet")
for m, n, v in (ok or res[:8]): print(f"  {n:34s} {v[0]:5.2f} | {v[1]:5.2f}  ({m:+.2f})")
