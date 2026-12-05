import numpy as np
import matplotlib.pyplot as plt

# Eksperyment 1: wpływ liczby interferogramów na jakość zobrazowania.
# Bez progowania i bez obliczania prawdopodobieństwa detekcji.

NY, NX = 96, 96
X0, Y0 = 48, 48
SIGMA = 8.0
AMPLITUDE = 0.12       # faza deformacyjna [rad]
NOISE_STD = 0.8        # odchylenie standardowe szumu [rad]
N_VALUES = [1, 2, 5, 10, 20]
N_MONTE_CARLO = 200
rng = np.random.default_rng(42)

# 1. Sztuczna deformacja: gładki sygnał Gaussa.
y, x = np.mgrid[0:NY, 0:NX]
true_signal = AMPLITUDE * np.exp(
    -((x-X0)**2 + (y-Y0)**2) / (2*SIGMA**2)
)

def wrap_phase(phi):
    return (phi + np.pi) % (2*np.pi) - np.pi

def circular_stack(phase_stack):
    # Średnia zespolona poprawnie uwzględnia cykliczność fazy.
    z_mean = np.mean(np.exp(1j*phase_stack), axis=0)
    return np.angle(z_mean), np.abs(z_mean)

# 2. Tworzymy 20 interferogramów z tym samym sygnałem i niezależnym szumem.
interferograms = []
for _ in range(max(N_VALUES)):
    noise = rng.normal(0, NOISE_STD, size=(NY, NX))
    interferograms.append(wrap_phase(true_signal + noise))
interferograms = np.stack(interferograms)

# 3. Obrazy wynikowe dla kolejnych liczebności stacku.
stack_maps = {}
for n in N_VALUES:
    stack_maps[n], _ = circular_stack(interferograms[:n])

vmin, vmax = -0.5, 0.5
fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
im = axes[0, 0].imshow(true_signal, cmap="RdBu_r", vmin=vmin, vmax=vmax)
axes[0, 0].set_title("Prawdziwa deformacja")
for ax, n in zip(axes.flat[1:], N_VALUES):
    im = ax.imshow(stack_maps[n], cmap="RdBu_r", vmin=vmin, vmax=vmax)
    ax.set_title(f"Stack: N = {n}")
for ax in axes.flat:
    ax.set_xlabel("Piksel X")
    ax.set_ylabel("Piksel Y")
fig.colorbar(im, ax=axes, label="Faza [rad]", shrink=0.85)
fig.suptitle("Zobrazowanie przy rosnącej liczbie interferogramów", fontsize=15)
plt.savefig("eksperyment1_porownanie_obrazow.png", dpi=180)
plt.show()

# 4. Ocena jakości: RMSE i korelacja z prawdziwym wzorcem.
# Dla każdego N wykonujemy wiele niezależnych prób z nowym szumem.
rmse_mean, rmse_std, corr_mean, corr_std = [], [], [], []
true_flat = true_signal.ravel()

for n in N_VALUES:
    rmses, corrs = [], []
    for _ in range(N_MONTE_CARLO):
        noise = rng.normal(0, NOISE_STD, size=(n, NY, NX))
        phase_stack = wrap_phase(true_signal[None, :, :] + noise)
        estimate, _ = circular_stack(phase_stack)
        rmses.append(np.sqrt(np.mean((estimate - true_signal)**2)))
        corrs.append(np.corrcoef(true_flat, estimate.ravel())[0, 1])

    rmse_mean.append(np.mean(rmses))
    rmse_std.append(np.std(rmses))
    corr_mean.append(np.mean(corrs))
    corr_std.append(np.std(corrs))

plt.figure(figsize=(8, 5))
plt.errorbar(N_VALUES, rmse_mean, yerr=rmse_std, marker="o", capsize=4)
plt.xlabel("Liczba interferogramów (N)")
plt.ylabel("RMSE fazy [rad] — mniej = lepiej")
plt.title("Błąd odtworzenia deformacji")
plt.xticks(N_VALUES)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("eksperyment1_rmse.png", dpi=180)
plt.show()

plt.figure(figsize=(8, 5))
plt.errorbar(N_VALUES, corr_mean, yerr=corr_std, marker="o", capsize=4)
plt.xlabel("Liczba interferogramów (N)")
plt.ylabel("Korelacja przestrzenna — więcej = lepiej")
plt.title("Podobieństwo obrazu do prawdziwej deformacji")
plt.xticks(N_VALUES)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("eksperyment1_korelacja.png", dpi=180)
plt.show()

print("Wyniki:")
for n, rm, corr in zip(N_VALUES, rmse_mean, corr_mean):
    print(f"N={n:2d}: RMSE={rm:.5f} rad, korelacja={corr:.4f}")
print("Wykresy zapisano jako PNG w bieżącym katalogu.")
