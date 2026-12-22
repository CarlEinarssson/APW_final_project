import numpy as np
import matplotlib.pyplot as plt
from strategy import load_prices

# Läs in priserna och ta bort datumkolumnen
prices = load_prices("train.csv").drop("AsOfDate")
assets = sorted(prices.columns)
P = prices.select(assets).to_numpy()

# Beräkna dagliga logavkastningar
returns = np.diff(np.log(P), axis=0)

# Beräkna korrelationsmatrisen (15x15)
C = np.corrcoef(returns, rowvar=False)

# Rita heatmap
fig, ax = plt.subplots(figsize=(11, 9))

im = ax.imshow(C, cmap="RdBu", vmin=-1, vmax=1)

# Namnge axlarna
ax.set_xticks(range(len(assets)), labels=assets)
ax.set_yticks(range(len(assets)), labels=assets)

# Skriv ut korrelationen i varje ruta
for (i, j), value in np.ndenumerate(C):
    ax.text(j, i, f"{value:.2f}",
            ha="center", va="center",
            color="white" if abs(value) > 0.6 else "black")

fig.colorbar(im, ax=ax, label="Korrelation")
ax.set_title("Korrelation mellan dagliga logavkastningar")

plt.tight_layout()
plt.show()