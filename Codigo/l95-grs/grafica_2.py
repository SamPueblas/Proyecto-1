import numpy as np
import matplotlib.pyplot as plt

L = [0, 1, 5]
n_obs = [1, 2, 4, 5, 8, 10, 20, 40]

# Cargar resultados guardados (sin re-ejecutar el modelo)
rmse_sin_norm = np.load("rmse_sin_norm.npy")
# (Si solo tuvieras el normalizado: rmse_sin_norm = np.load("rmse_norm_rapido.npy") * np.array([1.0, 0.1, 0.4, 1.0, 2.0, 0.1]))

nombres = ["Wind", "ROC", "NO", r"NO$_2$", r"O$_3$", "S(N)GN"]
colores = ["b", "g", "r"]

fig, axes = plt.subplots(3, 2, figsize=(11, 9.5), sharex=True)
axes = axes.ravel()

for r in range(6):
    for i, L_ in enumerate(L):
        axes[r].plot(
            n_obs,
            rmse_sin_norm[i, :, r],
            color=colores[i],
            marker=".",
            markersize=6,
            linewidth=1.5,
            label=f"L={L_}",
        )
    axes[r].set_title(nombres[r], fontweight="bold")
    axes[r].set_xlim(0, 40)
    axes[r].set_xticks(np.arange(0, 41, 5))
    axes[r].grid(True, linestyle=":", alpha=0.7)
    axes[r].legend(loc="upper right", frameon=True, edgecolor="black")

fig.supylabel("Average root mean square error", fontsize=12)
fig.supxlabel("Number of concentration observations", fontsize=12)
fig.tight_layout()
fig.savefig("figure8_sin_normalizar.png", dpi=300, bbox_inches="tight")
fig.savefig("figure8_sin_normalizar.pdf", bbox_inches="tight")