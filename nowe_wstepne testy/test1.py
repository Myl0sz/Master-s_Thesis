import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter


def generate_mogi_los(
    X: np.ndarray,
    Y: np.ndarray,
    x0: float = 0.0,
    y0: float = 0.0,
    depth: float = 2.5,
    max_subsidence_mm: float = 5.0,
    inc_deg: float = 38.0,
    heading_deg: float = -12.0,
) -> np.ndarray:
    """
    Generuje pole przemieszczeń LOS (w mm) dla izotropowego źródła punktowego (Mogi).
    Współrzędne X, Y oraz głębokość (depth) podawane w km.
    Ujemne wartości oznaczają osiadanie (oddalanie się od satelity).
    """
    dx = X - x0
    dy = Y - y0
    R = np.sqrt(dx**2 + dy**2 + depth**2)

    # Jednostkowy profil przemieszczeń Mogi (bez stałych sprężystych)
    ux = dx / (R**3)
    uy = dy / (R**3)
    uz = depth / (R**3)

    # Wektor jednostkowy kierunku do satelity (LOS) dla orbity prawostronnej
    inc = np.deg2rad(inc_deg)
    head = np.deg2rad(heading_deg)
    los_e = -np.sin(inc) * np.cos(head)
    los_n = np.sin(inc) * np.sin(head)
    los_u = np.cos(inc)

    # Rzut na LOS (znak minus dla deflacji / osiadania)
    los_raw = -(ux * los_e + uy * los_n + uz * los_u)

    # Skalowanie do zadanej maksymalnej amplitudy osiadania w mm
    scale = max_subsidence_mm / np.abs(np.min(los_raw))
    return los_raw * scale


def generate_turbulent_aps(
    shape: tuple[int, int],
    pixel_size_km: float,
    beta: float = 8.0 / 3.0,
    std_mm: float = 6.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Generuje przestrzennie skorelowany szum troposferyczny (APS)
    o widmie potęgowym P(k) ~ k^(-beta).
    """
    if rng is None:
        rng = np.random.default_rng()

    ny, nx = shape
    kx = np.fft.fftfreq(nx, d=pixel_size_km)
    ky = np.fft.fftfreq(ny, d=pixel_size_km)
    KX, KY = np.meshgrid(kx, ky)
    K = np.sqrt(KX**2 + KY**2)

    # Unikamy dzielenia przez zero dla składowej stałej (DC)
    K[0, 0] = np.inf
    amplitude_spectrum = K ** (-beta / 2.0)
    amplitude_spectrum[0, 0] = 0.0

    # Biały szum Gaussa przefiltrowany widmem potęgowym
    white_noise = rng.standard_normal((ny, nx))
    aps = np.real(np.fft.ifft2(np.fft.fft2(white_noise) * amplitude_spectrum))

    # Normalizacja do zadanego odchylenia standardowego (w mm)
    aps = (aps - np.mean(aps)) / np.std(aps) * std_mm
    return aps


def apply_two_stage_decorrelation(
    displacement_mm: np.ndarray,
    coherence_threshold: float = 0.2,
    looks: int = 20,
    wavelength_mm: float = 55.5,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Dwustopniowa dekorelacja:
1. Generuje syntetyczną mapę koherencji gamma i dodaje lokalny szum fazy
       (przeliczony na mm) zgodnie z liczbą looks.
2. Maskuje piksele o koherencji poniżej zadanego progu jako NaN.
    """
    if rng is None:
        rng = np.random.default_rng()

    shape = displacement_mm.shape

    # Syntetyczna mapa koherencji (symulacja płatów lasów, pól i terenów zurbanizowanych)
    raw_field = gaussian_filter(rng.standard_normal(shape), sigma=14)
    fine_field = gaussian_filter(rng.standard_normal(shape), sigma=3)
    combined = 0.8 * (raw_field / np.std(raw_field)) + 0.2 * (fine_field / np.std(fine_field))

    # Mapowanie sigmoidalne do przedziału [0.05, 0.95] ze średnią koherencją ~0.55
    coherence = 0.05 + 0.90 / (1.0 + np.exp(-(combined + 0.25)))

    # Etap 1: Odchylenie standardowe fazy (ograniczenie Crámera-Rao) -> przeliczenie na mm
    gamma_clipped = np.clip(coherence, 0.05, 0.999)
    sigma_phi = np.sqrt((1.0 - gamma_clipped**2) / (2.0 * looks * gamma_clipped**2))
    sigma_disp_mm = (wavelength_mm / (4.0 * np.pi)) * sigma_phi

    decorrelation_noise = rng.normal(loc=0.0, scale=sigma_disp_mm)
    noisy_disp = displacement_mm + decorrelation_noise

    # Etap 2: Maskowanie pikseli poniżej progu koherencji
    masked_disp = np.where(coherence >= coherence_threshold, noisy_disp, np.nan)

    return masked_disp, coherence


# --- GŁÓWNA SYMULACJA ---
if __name__ == "__main__":
    rng = np.random.default_rng(seed=42)

    # Siatka przestrzenna: 20 km x 20 km, rozdzielczość 100 m (200 x 200 pikseli)
    N = 200
    extent_km = 10.0
    coords = np.linspace(-extent_km, extent_km, N)
    pixel_size_km = coords[1] - coords[0]
    X, Y = np.meshgrid(coords, coords)

    # 1. Czyste pole przemieszczeń (Mogi, 5 mm osiadania na głębokości 2.5 km)
    clean_los = generate_mogi_los(X, Y, x0=0.5, y0=-0.5, depth=2.5, max_subsidence_mm=5.0)

    # 2. Szum atmosferyczny (turbulencja o sigma = 6 mm)
    aps_noise = generate_turbulent_aps(clean_los.shape, pixel_size_km, beta=8 / 3, std_mm=6.0, rng=rng)

    # 3. Połączenie sygnału z atmosferą i nałożenie dwustopniowej dekorelacji (próg < 0.2)
    final_los, coherence_map = apply_two_stage_decorrelation(
        clean_los + aps_noise,
        coherence_threshold=0.2,
        looks=20,
        rng=rng,
    )

    # --- WIZUALIZACJA ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    extent = [-extent_km, extent_km, -extent_km, extent_km]

    # Panel 1: Czysta deformacja (skala dopasowana do słabego sygnału ±5 mm)
    im0 = axes[0].imshow(clean_los, extent=extent, origin="lower", cmap="RdBu_r", vmin=-5, vmax=5)
    axes[0].set_title(f"1. Pure Mogi deformation\n(min: {np.min(clean_los):.1f} mm)")
    axes[0].set_xlabel("East [km]")
    axes[0].set_ylabel("North [km]")
    fig.colorbar(im0, ax=axes[0], label="LOS displacement [mm]", shrink=0.85)

    # Panel 2: Mapa koherencji
    im1 = axes[1].imshow(coherence_map, extent=extent, origin="lower", cmap="viridis", vmin=0, vmax=1)
    axes[1].contour(X, Y, coherence_map, levels=[0.2], colors="red", linewidths=1.0)
    masked_pct = np.isnan(final_los).mean() * 100
    axes[1].set_title(f"2. Coherence $\\gamma$ (treshold: 0.2)\nMasked: {masked_pct:.1f}% of pixels")
    axes[1].set_xlabel("East [km]")
    fig.colorbar(im1, ax=axes[1], label="Coherence [-]", shrink=0.85)

    # Panel 3: Wynikowe pole z szumem APS i dekorelacją (szersza skala barwna ±18 mm)
    cmap_noisy = plt.get_cmap("RdBu_r").copy()
    cmap_noisy.set_bad(color="lightgray")  # kolor dziur po dekorelacji (NaN)

    im2 = axes[2].imshow(final_los, extent=extent, origin="lower", cmap=cmap_noisy, vmin=-18, vmax=18)
    axes[2].set_title("3. Noisy LOS field (APS + decorrelation)")
    axes[2].set_xlabel("East [km]")
    fig.colorbar(im2, ax=axes[2], label="LOS displacement [mm]", shrink=0.85)

    plt.show()