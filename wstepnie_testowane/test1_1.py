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


def displacement_to_phase(d_los, wavelength=0.055465):
    """Przelicza przemieszczenie LOS [m] na fazę rozwiniętą [rad] i zawiniętą [-pi, pi]."""
    phi_unw = (4 * np.pi / wavelength) * d_los
    phi_wrap = np.angle(np.exp(1j * phi_unw))
    return phi_unw, phi_wrap


def generate_turbulent_aps(
    grid_size, pixel_size_m, rms_m=0.011, beta=8 / 3, seed=42
):
    """Generuje skorelowaną przestrzennie turbulencję troposferyczną (APS) [m]

    zgodnie z widmem potęgowym Kołmogorowa P(k) ~ k^(-8/3).
    """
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


def generate_realistic_decorrelation(
    X, Y, season_factor=0.0, n_looks=4, landscape_seed=101, noise_seed=101
):
    """Pierwszy model realistycznej dekorrelacji (3-skalowe lasy, obrócone zakrzywione pola,

    meandrująca rzeka ze starorzeczem) wzbogacony o sezonową zmienność wegetacji
    (season_factor in [0, 1]: 0 = pełnia wegetacji/lato, 1 = okres bezlistny/zima).
    """
    rng_land = np.random.default_rng(landscape_seed)
    rng_noise = np.random.default_rng(noise_seed)
    shape = X.shape

    # 1. Tło: teren odkryty / zurbanizowany o wysokiej spójności sygnału
    bg = gaussian_filter(rng_land.standard_normal(shape), sigma=15)
    bg = (bg - bg.min()) / (bg.max() - bg.min())
    coherence = 0.78 + 0.16 * bg

    # 2. Mozaika obróconych, nieregularnych pól uprawnych (domain warping)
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
    field_texture = gaussian_filter(rng_noise.standard_normal(shape), sigma=1.5)
    field_texture = (field_texture - field_texture.min()) / (
        field_texture.max() - field_texture.min()
    )
    # Sezonowy wzrost koherencji na polach uprawnych poza okresem wegetacyjnym
    field_season_boost = 0.42 * season_factor
    coherence[low_coh_fields] = (
        0.22
        + field_season_boost
        + 0.25 * field_vals[low_coh_fields]
        + 0.12 * field_texture[low_coh_fields]
    )

    # 3. Wieloskalowe kompleksy leśne o postrzępionych granicach
    f_macro = gaussian_filter(rng_land.standard_normal(shape), sigma=24)
    f_meso = gaussian_filter(rng_land.standard_normal(shape), sigma=7)
    f_micro = gaussian_filter(rng_land.standard_normal(shape), sigma=2)
    forest_score = (
        0.65 * (f_macro / np.std(f_macro))
        + 0.25 * (f_meso / np.std(f_meso))
        + 0.10 * (f_micro / np.std(f_micro))
    )
    forest_mask = forest_score > 0.42
    forest_season_boost = 0.34 * season_factor
    forest_grain = rng_noise.uniform(
        0.12 + forest_season_boost, 0.36 + forest_season_boost, size=shape
    )
    coherence[forest_mask] = forest_grain[forest_mask]

    # 4. Meandrująca rzeka z rozlewiskiem (trwała dekorrelacja wodna)
    warp_y = gaussian_filter(rng_land.standard_normal(shape), sigma=35) * 450.0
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
    coherence[water_mask] = rng_noise.uniform(0.05, 0.13, size=np.sum(water_mask))
    coherence = np.clip(coherence, 0.05, 0.96)

    # 5. Szum fazowy wg rozkładu Craméra-Rao + pełny szum jednostajny dla gamma < 0.22
    sigma_phi = (1.0 / np.sqrt(2.0 * n_looks)) * (
        np.sqrt(1.0 - coherence**2) / coherence
    )
    phase_noise = rng_noise.normal(0.0, sigma_phi)

    chaos_mask = coherence < 0.22
    phase_noise[chaos_mask] = rng_noise.uniform(
        -np.pi, np.pi, size=np.sum(chaos_mask)
    )
    return coherence, phase_noise


# 1. Konfiguracja siatki (10 km x 10 km, piksel 20 m)
grid_size = 500
extent_km = 5.0
x = np.linspace(-extent_km * 1000, extent_km * 1000, grid_size)
y = np.linspace(-extent_km * 1000, extent_km * 1000, grid_size)
X, Y = np.meshgrid(x, y)
pixel_size = x[1] - x[0]

# 2. Czysty sygnał wypiętrzenia (~5.0 cm -> ~1.9 prążka fazy)
x0, y0 = 600.0, -350.0
ue, un, uu = mogi_deformation(X, Y, x0, y0, depth=1800.0, dV=8.5e5)
d_signal = project_to_los(ue, un, uu, incidence_deg=38.0, heading_deg=-12.0)
phi_clean_unw, phi_clean_wrap = displacement_to_phase(d_signal)

# 3. Generowanie serii N = 30 interferogramów (APS + dekorrelacja, bez rampy)
N = 30
rng_meta = np.random.default_rng(seed=2026)
# Zróżnicowane warunki atmosferyczne (RMS od 4 mm do 20 mm) i sezonowe (0 = lato, 1 = zima)
aps_rms_series = rng_meta.uniform(0.004, 0.020, size=N)
season_series = 0.5 * (1.0 + np.cos(np.linspace(0, 4 * np.pi, N)))

interferograms = np.zeros((N, grid_size, grid_size))
coherences = np.zeros((N, grid_size, grid_size))

for k in range(N):
    d_aps = generate_turbulent_aps(
        grid_size, pixel_size, rms_m=aps_rms_series[k], seed=42 + k
    )
    phi_aps, _ = displacement_to_phase(d_aps)
    coh, phi_noise = generate_realistic_decorrelation(
        X,
        Y,
        season_factor=season_series[k],
        n_looks=4,
        landscape_seed=101,
        noise_seed=101 + k,
    )
    interferograms[k] = np.angle(
        np.exp(1j * (phi_clean_unw + phi_aps + phi_noise))
    )
    coherences[k] = coh

# 4. METODA A: Naiwne stackowanie (nie ważone)
phasors = np.exp(1j * interferograms)
stack_unweighted = np.angle(np.mean(phasors, axis=0))

# 5. METODA B: Stackowanie ważone koherencją i wariancją atmosfery (z 2. podejścia)
# a) Wagi pikselowe z odwrotności wariancji Craméra-Rao
coh_clipped = np.clip(coherences, 0.05, 0.92)
w_pixel = (coh_clipped**2) / (1.0 - coh_clipped**2)
w_pixel[coherences < 0.25] = 0.0

# b) Wagi globalne sceny (odwrotność wariancji APS estymowanej z pola dalekiego)
far_field_mask = np.sqrt((X - x0) ** 2 + (Y - y0) ** 2) > 3500.0
w_scene = np.zeros(N)
for k in range(N):
    valid_far = far_field_mask & (coherences[k] > 0.65)
    R_far = np.abs(np.mean(phasors[k][valid_far]))
    sigma_aps_est2 = -2.0 * np.log(np.clip(R_far, 0.05, 0.999))
    w_scene[k] = 1.0 / sigma_aps_est2

# c) Łączne ważenie w domenie zespolonej
weights_total = w_pixel * w_scene[:, None, None]
weighted_sum = np.sum(weights_total * phasors, axis=0)
total_weight_map = np.sum(weights_total, axis=0)
stack_weighted = np.where(
    total_weight_map > 0, np.angle(weighted_sum), np.nan
)

# 6. Wizualizacja porównawcza 2x2
fig, axes = plt.subplots(2, 2, figsize=(13, 11), constrained_layout=True)
extent = [-extent_km, extent_km, -extent_km, extent_km]

cmap_twilight = plt.get_cmap("twilight").copy()
cmap_twilight.set_bad(color="dimgray")

# Wybór zaszumionego letniego interferogramu do panelu B (niska koherencja + silny APS)
sample_idx = int(np.argmax(aps_rms_series * (1.0 - season_series)))

panels = [
    (phi_clean_wrap, "A. Czysty sygnał referencyjny\n(wypiętrzenie ~5.0 cm)"),
    (
        interferograms[sample_idx],
        f"B. Pojedynczy interferogram (N = 1)\n(APS RMS = {aps_rms_series[sample_idx]*100:.2f} cm + dekorrelacja)",
    ),
    (
        stack_unweighted,
        f"C. Naiwne stackowanie (N = {N})\n(bez wag — szum lasów, pól i APS zniekształca wynik)",
    ),
    (
        stack_weighted,
        f"D. Stack ważony koherencją i wariancją APS (N = {N})\n(odzyskana faza w lasach i na polach; woda na szaro)",
    ),
]

for ax, (img, title) in zip(axes.flat, panels):
    im = ax.imshow(
        img,
        extent=extent,
        origin="lower",
        cmap=cmap_twilight,
        vmin=-np.pi,
        vmax=np.pi,
    )
    ax.plot(x0 / 1000, y0 / 1000, "w+", markersize=10, label="Źródło")
    ax.set_title(title)
    ax.set_xlabel("Wschód [km]")
    ax.set_ylabel("Północ [km]")
    cbar = fig.colorbar(im, ax=ax, shrink=0.82, ticks=[-np.pi, 0, np.pi])
    cbar.ax.set_yticklabels(["$-\pi$", "0", "$\pi$"])
    cbar.set_label("Faza [rad]")

axes[0, 0].legend(loc="upper right")
plt.show()