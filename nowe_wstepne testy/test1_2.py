import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, zoom


# =====================================================================
# 1. SIMULATION FUNCTIONS (MOGI SUBSIDENCE [MM] + SEASONAL DECORRELATION)
# =====================================================================

def mogi_subsidence_los_mm(
    X, Y, x0, y0, depth, max_subsidence_mm=5.0, incidence_deg=38.0, heading_deg=-12.0
):
    """Computes clean LOS subsidence field [mm] for a Mogi source (negative = subsidence)."""
    dx = X - x0
    dy = Y - y0
    R = np.sqrt(dx**2 + dy**2 + depth**2)

    ux = -dx / (R**3)
    uy = -dy / (R**3)
    uz = -depth / (R**3)

    theta = np.deg2rad(incidence_deg)
    alpha = np.deg2rad(heading_deg)
    le = -np.sin(theta) * np.cos(alpha)
    ln = np.sin(theta) * np.sin(alpha)
    lu = np.cos(theta)

    d_los_raw = ux * le + uy * ln + uz * lu
    scale = max_subsidence_mm / np.abs(np.min(d_los_raw))
    return d_los_raw * scale


def generate_turbulent_aps_mm(
    grid_size, pixel_size_m, rms_mm=8.0, beta=8 / 3, seed=42
):
    """Generates spatially correlated tropospheric turbulence (APS) [mm]."""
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
    return (aps / np.std(aps)) * rms_mm


def generate_realistic_decorrelation_mm(
    X,
    Y,
    season_factor=0.0,
    n_looks=4,
    wavelength_mm=55.465,
    coh_threshold=0.25,
    landscape_seed=101,
    noise_seed=101,
):
    """Generates realistic coherence map, decorrelation noise [mm], and NaN mask."""
    rng_land = np.random.default_rng(landscape_seed)
    rng_noise = np.random.default_rng(noise_seed)
    shape = X.shape

    # 1. Bare / urban background
    bg = gaussian_filter(rng_land.standard_normal(shape), sigma=15)
    bg = (bg - bg.min()) / (bg.max() - bg.min())
    coherence = 0.78 + 0.16 * bg

    # 2. Rotated, warped agricultural fields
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
    coherence[low_coh_fields] = (
        0.22
        + 0.42 * season_factor
        + 0.25 * field_vals[low_coh_fields]
        + 0.12 * field_texture[low_coh_fields]
    )

    # 3. Multi-scale forest patches
    f_macro = gaussian_filter(rng_land.standard_normal(shape), sigma=24)
    f_meso = gaussian_filter(rng_land.standard_normal(shape), sigma=7)
    f_micro = gaussian_filter(rng_land.standard_normal(shape), sigma=2)
    forest_score = (
        0.65 * (f_macro / np.std(f_macro))
        + 0.25 * (f_meso / np.std(f_meso))
        + 0.10 * (f_micro / np.std(f_micro))
    )
    forest_mask = forest_score > 0.42
    forest_grain = rng_noise.uniform(
        0.12 + 0.34 * season_factor, 0.36 + 0.34 * season_factor, size=shape
    )
    coherence[forest_mask] = forest_grain[forest_mask]

    # 4. Meandering river and oxbow lake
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

    # 5. Cramér-Rao decorrelation noise [mm] + NaN masking below threshold
    sigma_phi = (1.0 / np.sqrt(2.0 * n_looks)) * (
        np.sqrt(1.0 - coherence**2) / coherence
    )
    sigma_disp_mm = (wavelength_mm / (4.0 * np.pi)) * sigma_phi
    disp_noise_mm = rng_noise.normal(0.0, sigma_disp_mm)

    valid_mask = coherence >= coh_threshold
    disp_noise_mm = np.where(valid_mask, disp_noise_mm, np.nan)

    return coherence, disp_noise_mm, sigma_disp_mm, water_mask


# =====================================================================
# 2. SPATIAL APS PREDICTION (SOURCE-MASKED ORDINARY KRIGING)
# =====================================================================

def remove_spatial_aps_kriging(
    disp_stack,
    coherences,
    sigma_decorr_stack,
    X,
    Y,
    x0,
    y0,
    source_mask_radius_m=2400.0,
    corr_length_m=2800.0,
    coarse_step=14,
):
    """
    Estimates and subtracts spatially correlated APS for each scene using
    Ordinary Kriging trained exclusively outside the candidate source zone.
    """
    n_events, ny, nx = disp_stack.shape
    dist_src = np.sqrt((X - x0) ** 2 + (Y - y0) ** 2)
    outside_source = dist_src > source_mask_radius_m

    # Coarse target grid for fast spatial APS reconstruction
    Xc = X[::coarse_step, ::coarse_step]
    Yc = Y[::coarse_step, ::coarse_step]
    c_shape = Xc.shape
    target_pts = np.column_stack([Xc.ravel(), Yc.ravel()])

    # Control points sampled outside the source zone
    ctrl_mask_coarse = (
        np.sqrt((Xc - x0) ** 2 + (Yc - y0) ** 2) > source_mask_radius_m
    )
    ctrl_indices = np.argwhere(ctrl_mask_coarse)
    ctrl_pts = np.column_stack([Xc[ctrl_mask_coarse], Yc[ctrl_mask_coarse]])
    n_ctrl = len(ctrl_pts)

    # Precompute spatial correlation matrices (exponential variogram model)
    dist_cc = np.linalg.norm(ctrl_pts[:, None, :] - ctrl_pts[None, :, :], axis=-1)
    dist_tc = np.linalg.norm(target_pts[:, None, :] - ctrl_pts[None, :, :], axis=-1)
    R_cc = np.exp(-dist_cc / corr_length_m)
    R_tc = np.exp(-dist_tc / corr_length_m)

    disp_clean_est = np.empty_like(disp_stack)
    zoom_factors = (ny / c_shape[0], nx / c_shape[1])

    for k in range(n_events):
        # Smooth scene with inverse-variance weights on valid high-coherence pixels
        valid_bg = outside_source & ~np.isnan(disp_stack[k]) & (coherences[k] > 0.45)
        w_bg = np.where(valid_bg, 1.0 / (sigma_decorr_stack[k] ** 2), 0.0)
        d_bg = np.where(valid_bg, disp_stack[k], 0.0)

        num = gaussian_filter(w_bg * d_bg, sigma=8)
        den = gaussian_filter(w_bg, sigma=8)
        smoothed_bg = np.where(den > 1e-6, num / den, 0.0)

        # Sample control observations and local nugget variance
        y_obs = smoothed_bg[::coarse_step, ::coarse_step][ctrl_mask_coarse]
        den_c = den[::coarse_step, ::coarse_step][ctrl_mask_coarse]
        sill_var = max(float(np.var(y_obs)), 1.0)
        nugget = np.where(den_c > 1e-4, 0.08 * sill_var, 5.0 * sill_var)

        # Ordinary Kriging system with unbiasedness constraint (Lagrange multiplier)
        K_mat = np.zeros((n_ctrl + 1, n_ctrl + 1), dtype=np.float64)
        K_mat[:n_ctrl, :n_ctrl] = sill_var * R_cc + np.diag(nugget)
        K_mat[:n_ctrl, -1] = 1.0
        K_mat[-1, :n_ctrl] = 1.0

        rhs = np.append(y_obs, 0.0)
        weights_krig = np.linalg.solve(K_mat, rhs)

        aps_coarse = (sill_var * R_tc) @ weights_krig[:n_ctrl] + weights_krig[-1]
        aps_coarse = aps_coarse.reshape(c_shape)

        # Upsample smooth APS field back to full resolution and subtract
        aps_full = zoom(aps_coarse, zoom_factors, order=3)[:ny, :nx]
        disp_clean_est[k] = disp_stack[k] - aps_full

    return disp_clean_est


# =====================================================================
# 3. GENERATE N = 30 SUBSIDENCE FIELDS [MM]
# =====================================================================

grid_size = 500
extent_km = 5.0
x = np.linspace(-extent_km * 1000, extent_km * 1000, grid_size)
y = np.linspace(-extent_km * 1000, extent_km * 1000, grid_size)
X, Y = np.meshgrid(x, y)
pixel_size = x[1] - x[0]

x0, y0 = 600.0, -350.0
d_clean_mm = mogi_subsidence_los_mm(
    X, Y, x0, y0, depth=1800.0, max_subsidence_mm=5.0, incidence_deg=38.0, heading_deg=-12.0
)

N = 30
rng_meta = np.random.default_rng(seed=2026)
aps_rms_series_mm = rng_meta.uniform(4.0, 18.0, size=N)
season_series = 0.5 * (1.0 + np.cos(np.linspace(0, 4 * np.pi, N)))

disp_stack = np.zeros((N, grid_size, grid_size))
coherences = np.zeros((N, grid_size, grid_size))
sigma_decorr_stack = np.zeros((N, grid_size, grid_size))

for k in range(N):
    d_aps_mm = generate_turbulent_aps_mm(
        grid_size, pixel_size, rms_mm=aps_rms_series_mm[k], seed=42 + k
    )
    coh, d_noise_mm, sigma_dec_mm, water_mask = generate_realistic_decorrelation_mm(
        X,
        Y,
        season_factor=season_series[k],
        n_looks=4,
        coh_threshold=0.25,
        landscape_seed=101,
        noise_seed=101 + k,
    )
    disp_stack[k] = d_clean_mm + d_aps_mm + d_noise_mm
    coherences[k] = coh
    sigma_decorr_stack[k] = sigma_dec_mm


# =====================================================================
# 4. COMPUTE WEIGHTS AND STACKING METHODS (M1 TO M5)
# =====================================================================

valid_obs = ~np.isnan(disp_stack)
w_pixel = np.where(valid_obs, 1.0 / (sigma_decorr_stack**2), 0.0)

# Scene weights before spatial APS removal (for M3 & M4)
far_field_mask = np.sqrt((X - x0) ** 2 + (Y - y0) ** 2) > 3500.0
w_scene = np.zeros(N)
for k in range(N):
    valid_far = far_field_mask & (coherences[k] > 0.65)
    total_far_var = np.var(disp_stack[k][valid_far])
    mean_dec_var = np.mean(sigma_decorr_stack[k][valid_far] ** 2)
    w_scene[k] = 1.0 / max(total_far_var - mean_dec_var, 0.5)

w_combined = w_pixel * w_scene[:, None, None]
disp_zeroed = np.where(valid_obs, disp_stack, 0.0)

# M5: Source-masked spatial APS Kriging removal + post-correction inverse variance weights
disp_aps_corrected = remove_spatial_aps_kriging(
    disp_stack, coherences, sigma_decorr_stack, X, Y, x0, y0
)
w_scene_post = np.zeros(N)
for k in range(N):
    valid_far = far_field_mask & (coherences[k] > 0.65)
    res_var = np.var(disp_aps_corrected[k][valid_far])
    mean_dec_var = np.mean(sigma_decorr_stack[k][valid_far] ** 2)
    w_scene_post[k] = 1.0 / max(res_var - mean_dec_var, 0.2)

w_combined_m5 = w_pixel * w_scene_post[:, None, None]
disp_m5_zeroed = np.where(valid_obs, disp_aps_corrected, 0.0)

methods = [
    "M1: Unweighted Mean (nanmean)",
    "M2: Coherence Weighted (IWV)",
    "M3: Coherence + Scene APS Var",
    "M4: M3 + Polarity Coh (PWS)",
    "M5: M4 + Masked Kriging APS",
]
colors = ["#7570b3", "#1b9e77", "#d95f02", "#e7298a", "#0072b2"]

rmse_curve = np.zeros((5, N))
peak_curve = np.zeros((5, N))

valid_land = ~water_mask
near_source_mask = valid_land & (np.sqrt((X - x0) ** 2 + (Y - y0) ** 2) <= 2200.0)


def compute_rmse(d_est, d_ref, mask):
    """Computes RMSE [mm] over valid pixels within the given mask."""
    v = mask & ~np.isnan(d_est)
    return float(np.sqrt(np.mean((d_est[v] - d_ref[v]) ** 2)))


final_stacks = []

for n in range(1, N + 1):
    # M1: Unweighted mean
    cnt1 = np.sum(valid_obs[:n], axis=0)
    s1 = np.where(cnt1 > 0, np.sum(disp_zeroed[:n], axis=0) / np.maximum(cnt1, 1), np.nan)

    # M2: Coherence weighted
    w2_sum = np.sum(w_pixel[:n], axis=0)
    s2 = np.where(
        w2_sum > 0,
        np.sum(w_pixel[:n] * disp_zeroed[:n], axis=0) / np.maximum(w2_sum, 1e-12),
        np.nan,
    )

    # M3: Coherence + Scene APS variance weighted
    w3_sum = np.sum(w_combined[:n], axis=0)
    s3 = np.where(
        w3_sum > 0,
        np.sum(w_combined[:n] * disp_zeroed[:n], axis=0) / np.maximum(w3_sum, 1e-12),
        np.nan,
    )

    # M4: M3 + Polarity-Weighted Stack (PWS)
    tau_mm = 1.0
    polarity_unit = np.where(
        valid_obs[:n], disp_zeroed[:n] / np.sqrt(disp_zeroed[:n] ** 2 + tau_mm**2), 0.0
    )
    polarity_coh = np.where(
        w3_sum > 0,
        np.abs(np.sum(w_combined[:n] * polarity_unit, axis=0) / np.maximum(w3_sum, 1e-12)) ** 0.5,
        0.0,
    )
    s4 = s3 * polarity_coh

    # M5: Source-masked spatial APS Kriging + IWV
    w5_sum = np.sum(w_combined_m5[:n], axis=0)
    s5 = np.where(
        w5_sum > 0,
        np.sum(w_combined_m5[:n] * disp_m5_zeroed[:n], axis=0) / np.maximum(w5_sum, 1e-12),
        np.nan,
    )

    for m_idx, st in enumerate([s1, s2, s3, s4, s5]):
        rmse_curve[m_idx, n - 1] = compute_rmse(st, d_clean_mm, valid_land)
        peak_curve[m_idx, n - 1] = float(np.nanmin(st[near_source_mask]))

    if n == N:
        final_stacks = [s1, s2, s3, s4, s5]


# =====================================================================
# FIGURE 1: SPATIAL SUBSIDENCE RECONSTRUCTIONS (ZERO-CENTERED SCALE)
# =====================================================================

fig1, axes1 = plt.subplots(1, 6, figsize=(23.5, 4.3), constrained_layout=True)
extent = [-extent_km, extent_km, -extent_km, extent_km]
cmap_disp = plt.get_cmap("RdBu_r").copy()
cmap_disp.set_bad(color="dimgray")

vmax_sym = 6.0

map_items = [(d_clean_mm, f"Ground Truth Mogi\n(min: {np.min(d_clean_mm):.2f} mm)")] + [
    (
        final_stacks[i],
        f"{methods[i]}\n"
        f"RMSE: {rmse_curve[i, -1]:.2f} mm | min: {peak_curve[i, -1]:.2f} mm",
    )
    for i in range(5)
]

for idx, (ax, (img, title)) in enumerate(zip(axes1, map_items)):
    im = ax.imshow(
        img,
        extent=extent,
        origin="lower",
        cmap=cmap_disp,
        vmin=-vmax_sym,
        vmax=vmax_sym,
    )
    ax.plot(x0 / 1000, y0 / 1000, "k+", markersize=8)
    ax.set_title(title, fontsize=9.2, fontweight="bold" if idx in (0, 5) else "normal")
    ax.set_xlabel("East [km]")
    if idx == 0:
        ax.set_ylabel("North [km]")

cbar1 = fig1.colorbar(im, ax=axes1, shrink=0.82, pad=0.008)
cbar1.set_label("LOS Displacement [mm] (negative = subsidence)")
fig1.suptitle(
    "Weak Subsidence Field Reconstruction (-5.0 mm) After N = 30 Events",
    fontsize=12.5,
    fontweight="bold",
)


# =====================================================================
# FIGURE 2: SINGLE RMSE CONVERGENCE PLOT (N = 1 -> 30)
# =====================================================================

fig2, ax_rmse = plt.subplots(1, 1, figsize=(10.5, 5.6), constrained_layout=True)
n_axis = np.arange(1, N + 1)

for m_idx, (label, col) in enumerate(zip(methods, colors)):
    lw = 2.8 if m_idx == 4 else (2.2 if m_idx in (2, 3) else 1.7)
    ls = "-" if m_idx in (2, 3, 4) else "--"
    ax_rmse.plot(n_axis, rmse_curve[m_idx], label=label, color=col, linewidth=lw, linestyle=ls)

ax_rmse.set_title(
    "Subsidence RMSE Convergence vs. Number of Stacked Events",
    fontsize=12,
    fontweight="bold",
)
ax_rmse.set_xlabel("Number of Stacked Displacement Fields (N)", fontsize=10.5)
ax_rmse.set_ylabel("Land Area RMSE [mm]", fontsize=10.5)
ax_rmse.set_xlim(1, N)
ax_rmse.set_ylim(0, None)
ax_rmse.grid(True, alpha=0.3)
ax_rmse.legend(loc="upper right", fontsize=9.5)

plt.show()