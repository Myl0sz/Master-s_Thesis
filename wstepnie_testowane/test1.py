import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter


def mogi_deformation(X, Y, x0, y0, depth, dV, nu=0.25):
    """Oblicza składowe 3D przemieszczenia powierzchni dla źródła Mogiego [m]."""
    dx = X - x0
    dy = Y - y0
    R = np.sqrt(dx**2 + dy**2 + depth**2)
    factor = (1 - nu) * dV / np.pi
    return factor * dx / (R**3), factor * dy / (R**3), factor * depth / (R**3)


def project_to_los(ue, un, uu, incidence_deg=38.0, heading_deg=-12.0):
    """Rzutuje przemieszczenia 3D na linię widzenia satelity (LOS) [m]."""
    theta = np.deg2rad(incidence_deg)
    alpha = np.deg2rad(heading_deg)
    le = -np.sin(theta) * np.cos(alpha)
    ln = np.sin(theta) * np.sin(alpha)
    lu = np.cos(theta)
    return ue * le + un * ln + uu * lu


def generate_turbulent_aps(
    grid_size, pixel_size_m, rms_m=0.014, beta=8 / 3, seed=42
):
    """Generuje skorelowaną przestrzennie turbulencję troposferyczną (APS)."""
    rng = np.random.default_rng(seed)
    white_noise = rng.standard_normal((grid_size, grid_size))
    fft_noise = np.fft.fft2(white_noise)

    freqs = np.fft.fftfreq(grid_size, d=pixel_size_m)
    KX, KY = np.meshgrid(freqs, freqs)
    K = np.sqrt(KX**2 + KY**2)
    K[0, 0] = 1.0

    power_filter = K ** (-beta / 2.0)
    power_filter[0, 0] = 0.0

    aps = np.real(np.fft.ifft2(fft_noise * power_filter))
    return (aps / np.std(aps)) * rms_m


def generate_orbital_ramp(X, Y, a_x=2.2e-6, a_y=-1.6e-6, a_xy=1.5e-10):
    """Generuje biliniową rampę orbitalną wzdłuż kadru [m]."""
    return a_x * X + a_y * Y + a_xy * X * Y


def generate_realistic_phase_noise(X, Y, n_looks=4, seed=101):
    """Generuje realistyczną mozaikę pokrycia terenu (lasy o organicznych brzegach,

    obrócone działki rolne, rzeka z rozlewiskami) i zwraca wynikowy szum fazowy [rad].
    """
    rng = np.random.default_rng(seed)
    shape = X.shape

    # 1. Tło: teren odkryty / zurbanizowany o wysokiej spójności sygnału
    bg = gaussian_filter(rng.standard_normal(shape), sigma=15)
    bg = (bg - bg.min()) / (bg.max() - bg.min())
    coherence = 0.78 + 0.16 * bg

    # 2. Mozaika obróconych, nieregularnych pól uprawnych
    angle = np.deg2rad(28.0)
    Xr = X * np.cos(angle) - Y * np.sin(angle)
    Yr = X * np.sin(angle) + Y * np.cos(angle)
    Xr += 180.0 * np.sin(Yr / 1400.0)
    Yr += 140.0 * np.cos(Xr / 1600.0)

    cell_x = np.floor(Xr / 420.0).astype(int)
    cell_y = np.floor(Yr / 260.0).astype(int)
    field_ids = (cell_x * 73856093) ^ (cell_y * 19349663)
    field_vals = (np.abs(field_ids) % 1000) / 1000.0

    low_coh_fields = field_vals < 0.32
    field_texture = gaussian_filter(rng.standard_normal(shape), sigma=1.5)
    field_texture = (field_texture - field_texture.min()) / (
        field_texture.max() - field_texture.min()
    )
    coherence[low_coh_fields] = (
        0.22
        + 0.25 * field_vals[low_coh_fields]
        + 0.12 * field_texture[low_coh_fields]
    )

    # 3. Wieloskalowe kompleksy leśne o postrzępionych granicach
    f_macro = gaussian_filter(rng.standard_normal(shape), sigma=24)
    f_meso = gaussian_filter(rng.standard_normal(shape), sigma=7)
    f_micro = gaussian_filter(rng.standard_normal(shape), sigma=2)
    forest_score = (
        0.65 * (f_macro / np.std(f_macro))
        + 0.25 * (f_meso / np.std(f_meso))
        + 0.10 * (f_micro / np.std(f_micro))
    )
    forest_mask = forest_score > 0.42
    forest_grain = rng.uniform(0.12, 0.36, size=shape)
    coherence[forest_mask] = forest_grain[forest_mask]

    # 4. Meandrująca rzeka z rozlewiskiem (całkowita dekorrelacja wodna)
    warp_y = gaussian_filter(rng.standard_normal(shape), sigma=35) * 450.0
    river_center = (
        1250.0 * np.sin((Y + warp_y) / 1700.0)
        + 320.0 * np.cos(Y / 520.0)
        - 1300.0
    )
    river_half_width = 95.0 + 55.0 * np.sin(Y / 650.0) ** 2
    river_mask = np.abs(X - river_center) < river_half_width

    dx_lake = X + 950.0 + 180.0 * np.sin(Y / 300.0)
    dy_lake = Y - 1350.0 + 150.0 * np.cos(X / 350.0)
    lake_mask = (dx_lake / 520.0) ** 2 + (dy_lake / 290.0) ** 2 < 1.0

    water_mask = river_mask | lake_mask
    coherence[water_mask] = rng.uniform(0.05, 0.13, size=np.sum(water_mask))
    coherence = np.clip(coherence, 0.05, 0.98)

    # 5. Szum fazowy wg rozkładu Craméra-Rao + pełny szum jednostajny na wodzie/gęstym lesie
    sigma_phi = (1.0 / np.sqrt(2.0 * n_looks)) * (
        np.sqrt(1.0 - coherence**2) / coherence
    )
    phase_noise = rng.normal(0.0, sigma_phi)

    chaos_mask = coherence < 0.22
    phase_noise[chaos_mask] = rng.uniform(
        -np.pi, np.pi, size=np.sum(chaos_mask)
    )
    return phase_noise


def displacement_to_phase(d_los, wavelength=0.055465):
    """Przelicza przemieszczenie LOS [m] na fazę rozwiniętą [rad] i zawiniętą [-pi, pi]."""
    phi_unw = (4 * np.pi / wavelength) * d_los
    phi_wrap = np.angle(np.exp(1j * phi_unw))
    return phi_unw, phi_wrap


# 1. Konfiguracja siatki (10 km x 10 km, piksel 20 m)
grid_size = 500
extent_km = 5.0
x = np.linspace(-extent_km * 1000, extent_km * 1000, grid_size)
y = np.linspace(-extent_km * 1000, extent_km * 1000, grid_size)
X, Y = np.meshgrid(x, y)
pixel_size = x[1] - x[0]

# 2. Czysty sygnał deformacji (~10.5 cm -> blisko 4 pełne prążki fazy)
x0, y0 = 600.0, -350.0
ue, un, uu = mogi_deformation(X, Y, x0, y0, depth=1800.0, dV=1.8e6)
d_signal = project_to_los(ue, un, uu, incidence_deg=38.0, heading_deg=-12.0)
phi_clean_unw, phi_clean_wrap = displacement_to_phase(d_signal)
num_fringes = (np.max(phi_clean_unw) - np.min(phi_clean_unw)) / (2 * np.pi)

# 3. Realistyczne zakłócenia: APS + rampa orbitalna + dekorrelacja
d_aps = generate_turbulent_aps(grid_size, pixel_size, rms_m=0.014, seed=42)
d_ramp = generate_orbital_ramp(X, Y, a_x=2.2e-6, a_y=-1.6e-6)
phase_decorr_noise = generate_realistic_phase_noise(
    X, Y, n_looks=4, seed=101
)

# 4. Złożenie wszystkiego na siebie
phi_atm_and_ramp, _ = displacement_to_phase(d_aps + d_ramp)
phi_total_unw = phi_clean_unw + phi_atm_and_ramp + phase_decorr_noise
phi_total_wrap = np.angle(np.exp(1j * phi_total_unw))

# 5. Wizualizacja 1x3
fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)
extent = [-extent_km, extent_km, -extent_km, extent_km]

# Panel A: Czyste przemieszczenie LOS [cm]
im0 = axes[0].imshow(
    d_signal * 100,
    extent=extent,
    origin="lower",
    cmap="RdBu_r",
    vmin=-11.0,
    vmax=11.0,
)
axes[0].plot(x0 / 1000, y0 / 1000, "k+", markersize=10, label="Źródło")
axes[0].set_title(
    f"A. Czyste przemieszczenie LOS\n(max: {np.max(d_signal)*100:.2f} cm)"
)
axes[0].legend(loc="upper right")
fig.colorbar(im0, ax=axes[0], shrink=0.82, label="Przemieszczenie [cm]")

# Panel B: Czysta zawinięta faza interferometryczna [-pi, pi]
im1 = axes[1].imshow(
    phi_clean_wrap,
    extent=extent,
    origin="lower",
    cmap="twilight",
    vmin=-np.pi,
    vmax=np.pi,
)
axes[1].plot(x0 / 1000, y0 / 1000, "k+", markersize=10)
axes[1].set_title(
    f"B. Czysta faza interferometryczna\n(~{num_fringes:.1f} prążka, bez zakłóceń)"
)
cbar1 = fig.colorbar(im1, ax=axes[1], shrink=0.82, ticks=[-np.pi, 0, np.pi])
cbar1.ax.set_yticklabels(["$-\pi$", "0", "$\pi$"])
cbar1.set_label("Faza [rad]")

# Panel C: Wszystko nałożone na siebie
im2 = axes[2].imshow(
    phi_total_wrap,
    extent=extent,
    origin="lower",
    cmap="twilight",
    vmin=-np.pi,
    vmax=np.pi,
)
axes[2].plot(x0 / 1000, y0 / 1000, "w+", markersize=10, label="Źródło")
axes[2].set_title(
    "C. Wszystko nałożone na siebie\n(sygnał + APS + rampa + dekorrelacja)"
)
axes[2].legend(loc="upper right")
cbar2 = fig.colorbar(im2, ax=axes[2], shrink=0.82, ticks=[-np.pi, 0, np.pi])
cbar2.ax.set_yticklabels(["$-\pi$", "0", "$\pi$"])
cbar2.set_label("Faza [rad]")

for ax in axes:
    ax.set_xlabel("Wschód [km]")
    ax.set_ylabel("Północ [km]")

plt.show()