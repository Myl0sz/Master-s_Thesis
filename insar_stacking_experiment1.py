import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

# Eksperyment 1 (rozszerzony): wpływ liczby interferogramów na jakość zobrazowania
# oraz porównanie szumu białego z przestrzennie skorelowanym szumem atmosferycznym,
# uwzględnieniem maski braków danych (dekorelacji) oraz miarami jakości (RMSE, korelacja, spójność fazowa, SNR).

NY, NX = 96, 96
X0, Y0 = 48, 48
SIGMA = 8.0
AMPLITUDE = 0.12         # amplituda deformacji [rad]
NOISE_STD = 0.8          # odchylenie standardowe szumu [rad]
ATMO_CORR_SIGMA = 10.0   # skala korelacji przestrzennej szumu atmosferycznego [piksele]
MISSING_FRAC = 0.25      # odsetek brakujących pikseli (dekorelacja) w każdym interferogramie
N_VALUES = [1, 2, 5, 10, 20]
N_MONTE_CARLO = 200
rng = np.random.default_rng(42)

# 1. Sztuczna deformacja: gładki sygnał Gaussa.
y, x = np.mgrid[0:NY, 0:NX]
true_signal = AMPLITUDE * np.exp(
    -((x - X0)**2 + (y - Y0)**2) / (2 * SIGMA**2)
)
signal_mask = true_signal > (0.2 * AMPLITUDE)
bg_mask = ~signal_mask


def wrap_phase(phi):
    return (phi + np.pi) % (2 * np.pi) - np.pi


def generate_noise(rng, shape, noise_std, corr_sigma=0.0):
    """Generuje szum biały (corr_sigma=0) lub przestrzennie skorelowany (atmosferyczny)."""
    raw = rng.normal(0.0, 1.0, size=shape)
    if corr_sigma > 0:
        if raw.ndim == 2:
            raw = gaussian_filter(raw, sigma=corr_sigma, mode="reflect")
        else:
            raw = np.stack([gaussian_filter(r, sigma=corr_sigma, mode="reflect") for r in raw])
    # Skalujemy wariancję do zadanej wartości noise_std
    std = np.std(raw, axis=(-2, -1), keepdims=True)
    return raw / np.where(std > 0, std, 1.0) * noise_std


def apply_decorrelation_mask(rng, stack, missing_frac):
    """Symuluje losowe plamy/piksele dekorelacji jako NaN."""
    if missing_frac <= 0:
        return stack
    masked = stack.astype(float).copy()
    for i in range(masked.shape[0]):
        # Gładkie pole losowe daje realistyczne "plamy" utraty koherencji
        patch = gaussian_filter(rng.normal(size=(NY, NX)), sigma=3.0)
        thresh = np.quantile(patch, missing_frac)
        masked[i][patch < thresh] = np.nan
    return masked


def circular_stack(phase_stack):
    """
    Średnia zespolona uwzględniająca cykliczność fazy oraz braki danych (NaN).
    Zwraca:
      - estymowaną fazę [rad]
      - spójność fazową |z_mean| w [0, 1] (odpowiednik koherencji czasowej / phase consistency)
      - liczbę ważnych obserwacji w każdym pikselu
    """
    valid = ~np.isnan(phase_stack)
    count = np.sum(valid, axis=0)
    z = np.where(valid, np.exp(1j * np.nan_to_num(phase_stack, nan=0.0)), 0.0 + 0.0j)
    z_sum = np.sum(z, axis=0)
    z_mean = np.divide(z_sum, count, out=np.zeros_like(z_sum), where=count > 0)

    est_phase = np.where(count > 0, np.angle(z_mean), np.nan)
    phase_coherence = np.where(count > 0, np.abs(z_mean), np.nan)
    return est_phase, phase_coherence, count


def phase_weighted_stack(phase_stack, nu=2.0):
    """
    Stack ważony spójnością fazową (inspiracja: Schimmel & Paulssen, 1997).
    Waga |z_mean|^nu tłumi obszary niespójne fazowo między zdarzeniami.
    """
    est_phase, coherence, count = circular_stack(phase_stack)
    weighted = est_phase * (coherence ** nu)
    return weighted, coherence, count


def compute_metrics(estimate, coherence, true_sig):
    """Oblicza RMSE, korelację przestrzenną, średnią spójność w strefie sygnału oraz SNR."""
    valid = ~np.isnan(estimate)
    if np.sum(valid) < 10:
        return np.nan, np.nan, np.nan, np.nan

    rmse = np.sqrt(np.mean((estimate[valid] - true_sig[valid]) ** 2))
    corr = np.corrcoef(true_sig[valid], estimate[valid])[0, 1]

    sig_valid = valid & signal_mask
    bg_valid = valid & bg_mask
    mean_coh_sig = np.mean(coherence[sig_valid]) if np.any(sig_valid) else np.nan

    peak_est = np.nanmax(estimate[sig_valid]) if np.any(sig_valid) else np.nan
    bg_std = np.nanstd(estimate[bg_valid]) if np.any(bg_valid) else np.nan
    snr = peak_est / bg_std if (bg_std is not None and bg_std > 0) else np.nan
    return rmse, corr, mean_coh_sig, snr


# 2. Pojedyncza realizacja dla wizualizacji porównawczej:
#    szum biały vs. szum atmosferyczny z dekorelacją.
max_n = max(N_VALUES)
white_stack = wrap_phase(true_signal[None, :, :] + generate_noise(rng, (max_n, NY, NX), NOISE_STD, corr_sigma=0.0))
atmo_stack = wrap_phase(true_signal[None, :, :] + generate_noise(rng, (max_n, NY, NX), NOISE_STD, corr_sigma=ATMO_CORR_SIGMA))
atmo_stack = apply_decorrelation_mask(rng, atmo_stack, MISSING_FRAC)

vmin, vmax = -0.5, 0.5
fig, axes = plt.subplots(3, len(N_VALUES) + 1, figsize=(18, 10), constrained_layout=True)

# Wiersz 0: szum biały (circular stack)
axes[0, 0].imshow(true_signal, cmap="RdBu_r", vmin=vmin, vmax=vmax)
axes[0, 0].set_title("Prawdziwy sygnał")
axes[0, 0].set_ylabel("Szum biały\n(Circular stack)")

# Wiersz 1: szum atmosferyczny + dekorelacja (circular stack)
axes[1, 0].imshow(true_signal, cmap="RdBu_r", vmin=vmin, vmax=vmax)
axes[1, 0].set_title("Prawdziwy sygnał")
axes[1, 0].set_ylabel("Szum atmosferyczny\n+ NaN (Circular)")

# Wiersz 2: szum atmosferyczny + dekorelacja (phase-weighted stack, nu=2)
axes[2, 0].imshow(true_signal, cmap="RdBu_r", vmin=vmin, vmax=vmax)
axes[2, 0].set_title("Prawdziwy sygnał")
axes[2, 0].set_ylabel("Szum atmosferyczny\n+ NaN (PWS, nu=2)")

for col, n in enumerate(N_VALUES, start=1):
    est_w, _, _ = circular_stack(white_stack[:n])
    est_a, _, _ = circular_stack(atmo_stack[:n])
    est_pws, _, _ = phase_weighted_stack(atmo_stack[:n], nu=2.0)

    im = axes[0, col].imshow(est_w, cmap="RdBu_r", vmin=vmin, vmax=vmax)
    axes[0, col].set_title(f"N = {n}")

    axes[1, col].imshow(est_a, cmap="RdBu_r", vmin=vmin, vmax=vmax)
    axes[1, col].set_title(f"N = {n}")

    axes[2, col].imshow(est_pws, cmap="RdBu_r", vmin=vmin, vmax=vmax)
    axes[2, col].set_title(f"N = {n}")

fig.colorbar(im, ax=axes, label="Faza [rad]", shrink=0.85)
fig.suptitle("Porównanie stackingu: szum biały vs. skorelowany szum atmosferyczny z dekorelacją", fontsize=14)
plt.savefig("eksperyment1_porownanie_obrazow_v2.png", dpi=180)
plt.close()

# 3. Symulacje Monte Carlo dla obu modeli szumu.
scenarios = {
    "Szum biały (Circular)": {"corr_sigma": 0.0, "missing": 0.0, "pws_nu": None},
    "Szum atmosferyczny + NaN (Circular)": {"corr_sigma": ATMO_CORR_SIGMA, "missing": MISSING_FRAC, "pws_nu": None},
    "Szum atmosferyczny + NaN (PWS nu=2)": {"corr_sigma": ATMO_CORR_SIGMA, "missing": MISSING_FRAC, "pws_nu": 2.0},
}

results = {name: {"rmse": [], "rmse_std": [], "corr": [], "corr_std": [], "coh": [], "snr": []} for name in scenarios}

for name, cfg in scenarios.items():
    for n in N_VALUES:
        rmses, corrs, cohs, snrs = [], [], [], []
        for _ in range(N_MONTE_CARLO):
            noise = generate_noise(rng, (n, NY, NX), NOISE_STD, corr_sigma=cfg["corr_sigma"])
            phase_stack = wrap_phase(true_signal[None, :, :] + noise)
            phase_stack = apply_decorrelation_mask(rng, phase_stack, cfg["missing"])

            if cfg["pws_nu"] is None:
                est, coh, _ = circular_stack(phase_stack)
            else:
                est, coh, _ = phase_weighted_stack(phase_stack, nu=cfg["pws_nu"])

            rmse, corr, mean_coh, snr = compute_metrics(est, coh, true_signal)
            rmses.append(rmse)
            corrs.append(corr)
            cohs.append(mean_coh)
            snrs.append(snr)

        results[name]["rmse"].append(np.nanmean(rmses))
        results[name]["rmse_std"].append(np.nanstd(rmses))
        results[name]["corr"].append(np.nanmean(corrs))
        results[name]["corr_std"].append(np.nanstd(corrs))
        results[name]["coh"].append(np.nanmean(cohs))
        results[name]["snr"].append(np.nanmean(snrs))

# 4. Zbiorcze wykresy metryk: RMSE, korelacja, spójność fazowa, SNR.
fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

for name, res in results.items():
    axes[0, 0].errorbar(N_VALUES, res["rmse"], yerr=res["rmse_std"], marker="o", capsize=3, label=name)
    axes[0, 1].errorbar(N_VALUES, res["corr"], yerr=res["corr_std"], marker="o", capsize=3, label=name)
    axes[1, 0].plot(N_VALUES, res["coh"], marker="s", label=name)
    axes[1, 1].plot(N_VALUES, res["snr"], marker="^", label=name)

axes[0, 0].set_title("RMSE fazy [rad] (mniej = lepiej)")
axes[0, 0].set_ylabel("RMSE [rad]")

axes[0, 1].set_title("Korelacja przestrzenna (więcej = lepiej)")
axes[0, 1].set_ylabel("Korelacja Pearsona")

axes[1, 0].set_title("Średnia spójność fazowa |z_mean| w strefie sygnału")
axes[1, 0].set_ylabel("Spójność fazowa [-]")

axes[1, 1].set_title("Estymowany SNR (amplituda sygnału / std tła)")
axes[1, 1].set_ylabel("SNR [-]")

for ax in axes.flat:
    ax.set_xlabel("Liczba interferogramów (N)")
    ax.set_xticks(N_VALUES)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

fig.suptitle("Monte Carlo: wpływ korelacji przestrzennej szumu, braków danych i ważenia PWS", fontsize=13)
plt.savefig("eksperyment1_metryki_v2.png", dpi=180)
plt.close()

print("Podsumowanie wyników (średnie z Monte Carlo):")
for name, res in results.items():
    print(f"\n--- {name} ---")
    for i, n in enumerate(N_VALUES):
        print(
            f"N={n:2d}: RMSE={res['rmse'][i]:.4f} rad | "
            f"Corr={res['corr'][i]:.4f} | "
            f"Coh={res['coh'][i]:.4f} | "
            f"SNR={res['snr'][i]:.2f}"
        )