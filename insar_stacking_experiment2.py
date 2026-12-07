import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

# Eksperyment 2: usuwanie wielkoskalowego szumu atmosferycznego i wydobycie słabego sygnału
# przy stałym położeniu źródła oraz obecności braków danych (NaN).

NY, NX = 96, 96
X0, Y0 = 48, 48
SIGMA = 8.0
AMPLITUDE = 0.12          # amplituda deformacji [rad]
NOISE_STD = 0.8           # odchylenie standardowe szumu atmosferycznego [rad]
ATMO_CORR_SIGMA = 14.0    # skala korelacji przestrzennej szumu atmosferycznego [piksele]
MISSING_FRAC = 0.25       # odsetek brakujących pikseli (dekorelacja)
N_VALUES = [1, 2, 5, 10, 20, 40]
N_MONTE_CARLO = 200
rng = np.random.default_rng(42)

# 1. Prawdziwa deformacja (stały punkt w środku kadru)
y, x = np.mgrid[0:NY, 0:NX]
true_signal = AMPLITUDE * np.exp(
    -((x - X0)**2 + (y - Y0)**2) / (2 * SIGMA**2)
)
signal_mask = true_signal > (0.2 * AMPLITUDE)
bg_mask = ~signal_mask


def wrap_phase(phi):
    return (phi + np.pi) % (2 * np.pi) - np.pi


def generate_atmo_noise(rng, shape, noise_std, corr_sigma):
    """Generuje przestrzennie skorelowany szum atmosferyczny o zadanej wariancji."""
    raw = rng.normal(0.0, 1.0, size=shape)
    if raw.ndim == 2:
        raw = gaussian_filter(raw, sigma=corr_sigma, mode="reflect")
    else:
        raw = np.stack([gaussian_filter(r, sigma=corr_sigma, mode="reflect") for r in raw])
    std = np.std(raw, axis=(-2, -1), keepdims=True)
    return raw / np.where(std > 0, std, 1.0) * noise_std


def apply_decorrelation_mask(rng, stack, missing_frac):
    """Symuluje losowe plamy dekorelacji jako NaN."""
    if missing_frac <= 0:
        return stack
    masked = stack.astype(float).copy()
    for i in range(masked.shape[0]):
        patch = gaussian_filter(rng.normal(size=(NY, NX)), sigma=3.0)
        thresh = np.quantile(patch, missing_frac)
        masked[i][patch < thresh] = np.nan
    return masked


def circular_stack(phase_stack, weights=None):
    """
    Średnia zespolona uwzględniająca NaN oraz opcjonalne wagi dla każdego interferogramu.
    weights: 1D tablica długości N (np. odwrotność wariancji tła w danym interferogramie).
    """
    valid = ~np.isnan(phase_stack)
    n_imgs = phase_stack.shape[0]
    if weights is None:
        w = np.ones((n_imgs, 1, 1), dtype=float)
    else:
        w = np.asarray(weights, dtype=float)[:, None, None]

    w_valid = np.where(valid, w, 0.0)
    w_sum = np.sum(w_valid, axis=0)

    z = np.where(valid, w * np.exp(1j * np.nan_to_num(phase_stack, nan=0.0)), 0.0 + 0.0j)
    z_sum = np.sum(z, axis=0)
    z_mean = np.divide(z_sum, w_sum, out=np.zeros_like(z_sum), where=w_sum > 0)

    est_phase = np.where(w_sum > 0, np.angle(z_mean), np.nan)
    phase_coherence = np.where(w_sum > 0, np.abs(z_mean), np.nan)
    return est_phase, phase_coherence


def normalized_gaussian_filter_nan(img, sigma):
    """Wygładzanie filtrem Gaussa poprawnie obsługujące piksele NaN."""
    valid = ~np.isnan(img)
    vals = np.where(valid, img, 0.0)
    weights = valid.astype(float)

    smooth_vals = gaussian_filter(vals, sigma=sigma, mode="reflect")
    smooth_weights = gaussian_filter(weights, sigma=sigma, mode="reflect")
    out = np.divide(smooth_vals, smooth_weights, out=np.full_like(img, np.nan), where=smooth_weights > 1e-6)
    out[~valid] = np.nan
    return out


def detrend_atmosphere_highpass(phase_stack, bg_sigma=22.0):
    """
    Strategia 1 (High-pass): estymuje wielkoskalową „chmurę” atmosferyczną
    bardzo szerokim filtrem Gaussa i odejmuje ją od każdego interferogramu.
    """
    cleaned = np.empty_like(phase_stack)
    for i in range(phase_stack.shape[0]):
        large_scale_bg = normalized_gaussian_filter_nan(phase_stack[i], sigma=bg_sigma)
        cleaned[i] = wrap_phase(phase_stack[i] - large_scale_bg)
    return cleaned


def detrend_atmosphere_poly(phase_stack, exclusion_mask):
    """
    Strategia 2 (Dopasowanie tła wokół kandydata):
    Dopasowuje gładką powierzchnię wielomianową (stopnia 2) wyłącznie do pikseli tła
    (poza strefą spodziewanego sygnału), aby nie wycinać samego szczytu deformacji.
    """
    cleaned = np.empty_like(phase_stack)
    xn = (x - NX / 2.0) / (NX / 2.0)
    yn = (y - NY / 2.0) / (NY / 2.0)
    design_full = np.column_stack([
        np.ones(NY * NX),
        xn.ravel(),
        yn.ravel(),
        (xn**2).ravel(),
        (xn * yn).ravel(),
        (yn**2).ravel(),
    ])

    for i in range(phase_stack.shape[0]):
        img = phase_stack[i]
        fit_mask = (~np.isnan(img)) & (~exclusion_mask)
        if np.sum(fit_mask) < 20:
            cleaned[i] = img
            continue
        A = design_full[fit_mask.ravel()]
        b = img[fit_mask]
        coeffs, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        trend = (design_full @ coeffs).reshape(NY, NX)
        cleaned[i] = wrap_phase(img - trend)
    return cleaned


def compute_bg_inverse_variance_weights(phase_stack, exclusion_mask):
    """
    Oblicza wagi 1 / var(tła) dla każdego interferogramu — czystsze obrazy
    dostają większy głos przy składaniu.
    """
    weights = []
    for i in range(phase_stack.shape[0]):
        bg_vals = phase_stack[i][(~np.isnan(phase_stack[i])) & (~exclusion_mask)]
        var = np.var(bg_vals) if bg_vals.size > 10 else 1.0
        weights.append(1.0 / max(var, 1e-4))
    return np.array(weights)


def matched_filter_map(estimate):
    """
    Strategia 3 (Wygładzenie dopasowane do skali sygnału):
    Tłumi drobnoziarniste pozostałości szumu w skali zbliżonej do szerokości źródła.
    """
    valid = ~np.isnan(estimate)
    if np.sum(valid) < 10:
        return estimate
    est_filled = np.where(valid, estimate, 0.0)
    num = gaussian_filter(est_filled, sigma=SIGMA * 0.6, mode="reflect")
    den = gaussian_filter(valid.astype(float), sigma=SIGMA * 0.6, mode="reflect")
    out = np.divide(num, den, out=np.full_like(estimate, np.nan), where=den > 0.2)
    out[~valid] = np.nan
    return out


def compute_metrics(estimate, coherence, true_sig):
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


# 2. Pojedyncza realizacja do wizualnego porównania metod redukcji atmosfery
max_n = max(N_VALUES)
raw_noises = []
for _ in range(max_n):
    scale = rng.uniform(0.5, 1.6)
    raw_noises.append(generate_atmo_noise(rng, (NY, NX), NOISE_STD * scale, corr_sigma=ATMO_CORR_SIGMA))
raw_noises = np.stack(raw_noises)

raw_stack = wrap_phase(true_signal[None, :, :] + raw_noises)
raw_stack = apply_decorrelation_mask(rng, raw_stack, MISSING_FRAC)

poly_cleaned_stack = detrend_atmosphere_poly(raw_stack, exclusion_mask=signal_mask)
hp_cleaned_stack = detrend_atmosphere_highpass(raw_stack, bg_sigma=22.0)

cmap = plt.get_cmap("RdBu_r").copy()
cmap.set_bad("lightgray")

vmin, vmax = -0.25, 0.25
fig, axes = plt.subplots(4, len(N_VALUES) + 1, figsize=(18, 13), constrained_layout=True)

row_labels = [
    "1. Surowy stack\n(bez korekcji atmo)",
    "2. Odjęcie trendu tła\n(wielomian poza źródłem)",
    "3. Filtr high-pass\n(odjęcie gładkiej chmury)",
    "4. High-pass + wagi 1/var\n+ wygładzenie wzorcowe",
]

for r in range(4):
    axes[r, 0].imshow(true_signal, cmap=cmap, vmin=vmin, vmax=vmax)
    axes[r, 0].set_title("Prawdziwy sygnał")
    axes[r, 0].set_ylabel(row_labels[r])

for col, n in enumerate(N_VALUES, start=1):
    est_raw, _ = circular_stack(raw_stack[:n])
    est_poly, _ = circular_stack(poly_cleaned_stack[:n])
    est_hp, _ = circular_stack(hp_cleaned_stack[:n])

    w_hp = compute_bg_inverse_variance_weights(hp_cleaned_stack[:n], exclusion_mask=signal_mask)
    est_hp_w, _ = circular_stack(hp_cleaned_stack[:n], weights=w_hp)
    est_hp_mf = matched_filter_map(est_hp_w)

    for r, est in enumerate([est_raw, est_poly, est_hp, est_hp_mf]):
        im = axes[r, col].imshow(est, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[r, col].set_title(f"N = {n}")

fig.colorbar(im, ax=axes, label="Faza [rad] (szary = NaN)", shrink=0.85)
fig.suptitle("Eksperyment 2: Redukcja szumu atmosferycznego i wydobycie słabego sygnału (0.12 rad)", fontsize=14)
plt.savefig("eksperyment2_redukcja_atmosfery_obrazy.png", dpi=180)
plt.close()

# 3. Symulacje Monte Carlo porównujące wszystkie 4 podejścia
methods = [
    "1. Surowy circular stack",
    "2. Odjęcie trendu tła (wielomian)",
    "3. Filtr high-pass (odjęcie chmury)",
    "4. High-pass + wagi 1/var + filtr wzorcowy",
]
results = {m: {"rmse": [], "corr": [], "snr": []} for m in methods}

for n in N_VALUES:
    buf = {m: {"rmse": [], "corr": [], "snr": []} for m in methods}
    for _ in range(N_MONTE_CARLO):
        noises = np.stack([
            generate_atmo_noise(rng, (NY, NX), NOISE_STD * rng.uniform(0.5, 1.6), corr_sigma=ATMO_CORR_SIGMA)
            for _ in range(n)
        ])
        stack = wrap_phase(true_signal[None, :, :] + noises)
        stack = apply_decorrelation_mask(rng, stack, MISSING_FRAC)

        est1, coh1 = circular_stack(stack)

        s_poly = detrend_atmosphere_poly(stack, exclusion_mask=signal_mask)
        est2, coh2 = circular_stack(s_poly)

        s_hp = detrend_atmosphere_highpass(stack, bg_sigma=22.0)
        est3, coh3 = circular_stack(s_hp)

        w_hp = compute_bg_inverse_variance_weights(s_hp, exclusion_mask=signal_mask)
        est4_raw, coh4 = circular_stack(s_hp, weights=w_hp)
        est4 = matched_filter_map(est4_raw)

        for m, (est, coh) in zip(methods, [(est1, coh1), (est2, coh2), (est3, coh3), (est4, coh4)]):
            rmse, corr, _, snr = compute_metrics(est, coh, true_signal)
            buf[m]["rmse"].append(rmse)
            buf[m]["corr"].append(corr)
            buf[m]["snr"].append(snr)

    for m in methods:
        results[m]["rmse"].append(np.nanmean(buf[m]["rmse"]))
        results[m]["corr"].append(np.nanmean(buf[m]["corr"]))
        results[m]["snr"].append(np.nanmean(buf[m]["snr"]))

# 4. Wykres zbiorczy metryk
fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)

for m in methods:
    axes[0].plot(N_VALUES, results[m]["rmse"], marker="o", label=m)
    axes[1].plot(N_VALUES, results[m]["corr"], marker="o", label=m)
    axes[2].plot(N_VALUES, results[m]["snr"], marker="o", label=m)

axes[0].set_title("RMSE fazy [rad] (mniej = lepiej)")
axes[0].set_ylabel("RMSE [rad]")

axes[1].set_title("Korelacja przestrzenna z sygnałem (więcej = lepiej)")
axes[1].set_ylabel("Korelacja Pearsona")

axes[2].set_title("SNR (amplituda sygnału / szum tła)")
axes[2].set_ylabel("SNR [-]")

for ax in axes:
    ax.set_xlabel("Liczba interferogramów (N)")
    ax.set_xticks(N_VALUES)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

fig.suptitle("Monte Carlo: skuteczność metod usuwania szumu atmosferycznego w InSAR", fontsize=13)
plt.savefig("eksperyment2_redukcja_atmosfery_metryki.png", dpi=180)
plt.close()

print("Podsumowanie wyników (średnie z Monte Carlo):")
for m in methods:
    print(f"\n--- {m} ---")
    for i, n in enumerate(N_VALUES):
        print(
            f"N={n:2d}: RMSE={results[m]['rmse'][i]:.4f} rad | "
            f"Corr={results[m]['corr'][i]:.4f} | "
            f"SNR={results[m]['snr'][i]:.2f}"
        )
