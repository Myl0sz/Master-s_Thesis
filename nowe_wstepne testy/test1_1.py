import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter


def generate_mogi_los(
    X: np.ndarray,
    Y: np.ndarray,
    x0: float = 0.5,
    y0: float = -0.5,
    depth: float = 2.5,
    max_subsidence_mm: float = 5.0,
    inc_deg: float = 38.0,
    heading_deg: float = -12.0,
) -> np.ndarray:
    """Generuje czyste pole przemieszczeń LOS (w mm) dla źródła Mogi."""
    dx = X - x0
    dy = Y - y0
    R = np.sqrt(dx**2 + dy**2 + depth**2)

    ux = dx / (R**3)
    uy = dy / (R**3)
    uz = depth / (R**3)

    inc = np.deg2rad(inc_deg)
    head = np.deg2rad(heading_deg)
    los_e = -np.sin(inc) * np.cos(head)
    los_n = np.sin(inc) * np.sin(head)
    los_u = np.cos(inc)

    los_raw = -(ux * los_e + uy * los_n + uz * los_u)
    scale = max_subsidence_mm / np.abs(np.min(los_raw))
    return los_raw * scale


def generate_turbulent_aps(
    shape: tuple[int, int],
    pixel_size_km: float,
    beta: float = 8.0 / 3.0,
    std_mm: float = 6.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generuje przestrzennie skorelowany szum troposferyczny P(k) ~ k^(-beta)."""
    if rng is None:
        rng = np.random.default_rng()

    ny, nx = shape
    kx = np.fft.fftfreq(nx, d=pixel_size_km)
    ky = np.fft.fftfreq(ny, d=pixel_size_km)
    KX, KY = np.meshgrid(kx, ky)
    K = np.sqrt(KX**2 + KY**2)

    K[0, 0] = np.inf
    amplitude_spectrum = K ** (-beta / 2.0)
    amplitude_spectrum[0, 0] = 0.0

    white_noise = rng.standard_normal((ny, nx))
    aps = np.real(np.fft.ifft2(np.fft.fft2(white_noise) * amplitude_spectrum))
    return (aps - np.mean(aps)) / np.std(aps) * std_mm


def apply_two_stage_decorrelation(
    displacement_mm: np.ndarray,
    coherence_threshold: float = 0.2,
    looks: int = 20,
    wavelength_mm: float = 55.5,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Dodaje lokalny szum fazy zależny od koherencji oraz maskuje piksele < próg."""
    if rng is None:
        rng = np.random.default_rng()

    shape = displacement_mm.shape
    raw_field = gaussian_filter(rng.standard_normal(shape), sigma=14)
    fine_field = gaussian_filter(rng.standard_normal(shape), sigma=3)
    combined = 0.8 * (raw_field / np.std(raw_field)) + 0.2 * (fine_field / np.std(fine_field))

    coherence = 0.05 + 0.90 / (1.0 + np.exp(-(combined + 0.25)))

    gamma_clipped = np.clip(coherence, 0.05, 0.999)
    sigma_phi = np.sqrt((1.0 - gamma_clipped**2) / (2.0 * looks * gamma_clipped**2))
    sigma_disp_mm = (wavelength_mm / (4.0 * np.pi)) * sigma_phi

    noisy_disp = displacement_mm + rng.normal(loc=0.0, scale=sigma_disp_mm)
    masked_disp = np.where(coherence >= coherence_threshold, noisy_disp, np.nan)
    return masked_disp, coherence


# --- GENEROWANIE 30 ZDARZEŃ ---
if __name__ == "__main__":
    rng = np.random.default_rng(seed=123)

    n_events = 30
    grid_size = 200
    extent_km = 10.0

    coords = np.linspace(-extent_km, extent_km, grid_size)
    pixel_size_km = coords[1] - coords[0]
    X, Y = np.meshgrid(coords, coords)

    # Wspólny, identyczny dla wszystkich 30 zdarzeń sygnał deformacji (-5 mm)
    clean_los = generate_mogi_los(X, Y, x0=0.5, y0=-0.5, depth=2.5, max_subsidence_mm=5.0)

    # Tablice na zestaw 30 interferogramów i map koherencji
    noisy_stack = np.empty((n_events, grid_size, grid_size), dtype=np.float64)
    coherence_stack = np.empty((n_events, grid_size, grid_size), dtype=np.float64)

    for i in range(n_events):
        aps = generate_turbulent_aps((grid_size, grid_size), pixel_size_km, beta=8 / 3, std_mm=6.0, rng=rng)
        noisy_los, coh = apply_two_stage_decorrelation(
            clean_los + aps,
            coherence_threshold=0.2,
            looks=20,
            rng=rng,
        )
        noisy_stack[i] = noisy_los
        coherence_stack[i] = coh

    # --- WIZUALIZACJA SIATKI 5 x 6 ---
    n_rows, n_cols = 5, 6
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(16, 13),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="lightgray")
    extent = [-extent_km, extent_km, -extent_km, extent_km]

    for idx, ax in enumerate(axes.flat):
        im = ax.imshow(
            noisy_stack[idx],
            extent=extent,
            origin="lower",
            cmap=cmap,
            vmin=-18,
            vmax=18,
        )
        nan_pct = np.isnan(noisy_stack[idx]).mean() * 100
        ax.set_title(f"#{idx + 1:02d} (NaN: {nan_pct:.0f}%)", fontsize=9.5)

        if idx >= (n_rows - 1) * n_cols:
            ax.set_xlabel("East [km]", fontsize=8.5)
        if idx % n_cols == 0:
            ax.set_ylabel("North [km]", fontsize=8.5)

    fig.suptitle(
        "30 noisy LOS displacement fields (common Mogi signal -5 mm + random APS 6 mm + decorrelation γ < 0.2)",
        fontsize=13,
        fontweight="bold",
    )
    cbar = fig.colorbar(im, ax=axes, orientation="vertical", fraction=0.018, pad=0.015)
    cbar.set_label("LOS displacement [mm]", fontsize=11)

    plt.show()