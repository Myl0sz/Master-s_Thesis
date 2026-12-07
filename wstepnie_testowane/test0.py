import matplotlib.pyplot as plt
import numpy as np


def generate_mogi_uplift_phase(
    X,
    Y,
    x0=600.0,
    y0=-350.0,
    depth=1800.0,
    dV=8.5e5,
    nu=0.25,
    incidence_deg=38.0,
    heading_deg=-12.0,
    wavelength=0.055465,
):
    """Oblicza czystą fazę interferometryczną dla wypiętrzenia ~5 cm."""
    dx = X - x0
    dy = Y - y0
    R = np.sqrt(dx**2 + dy**2 + depth**2)

    factor = (1.0 - nu) * dV / np.pi
    ue = factor * dx / (R**3)
    un = factor * dy / (R**3)
    uu = factor * depth / (R**3)

    theta = np.deg2rad(incidence_deg)
    alpha = np.deg2rad(heading_deg)
    le = -np.sin(theta) * np.cos(alpha)
    ln = np.sin(theta) * np.sin(alpha)
    lu = np.cos(theta)
    d_los = ue * le + un * ln + uu * lu

    phi_unw = (4.0 * np.pi / wavelength) * d_los
    phi_wrap = np.angle(np.exp(1j * phi_unw))
    return d_los, phi_unw, phi_wrap


# 1. Konfiguracja siatki (10 km x 10 km, piksel 20 m)
grid_size = 500
extent_km = 5.0
x = np.linspace(-extent_km * 1000, extent_km * 1000, grid_size)
y = np.linspace(-extent_km * 1000, extent_km * 1000, grid_size)
X, Y = np.meshgrid(x, y)

# 2. Czysta faza wypiętrzenia (~5.0 cm -> ~1.9 prążka fazy)
x0, y0 = 600.0, -350.0
d_los, phi_clean_unw, phi_clean_wrap = generate_mogi_uplift_phase(
    X, Y, x0=x0, y0=y0, depth=1800.0, dV=8.5e5
)
num_fringes = (np.max(phi_clean_unw) - np.min(phi_clean_unw)) / (2 * np.pi)

# 3. Generowanie serii maksymalnie N = 30 zaszumionych interferogramów
max_stacks = 30
noise_std_rad = 2.2
rng = np.random.default_rng(seed=2026)

white_noise = rng.normal(
    loc=0.0, scale=noise_std_rad, size=(max_stacks, grid_size, grid_size)
)
noisy_wrapped = np.angle(
    np.exp(1j * (phi_clean_unw[None, :, :] + white_noise))
)
phasors = np.exp(1j * noisy_wrapped)

# 4. Wybór 5 kroków pośrednich do max 30 złożeń
steps = [1, 4, 10, 20, 30]
stacked_stages = [
    np.angle(np.mean(phasors[:k], axis=0)) for k in steps
]

# 5. Wizualizacja 2x3
fig, axes = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)
extent = [-extent_km, extent_km, -extent_km, extent_km]

panels = [
    (
        phi_clean_wrap,
        f"Wzorzec: czyste wypiętrzenie (~{num_fringes:.1f} prążka)\n"
        f"(max d_LOS = {np.max(d_los)*100:.2f} cm)",
    )
] + [
    (
        img,
        f"Krok {idx}: N = {k} {'złożenie' if k == 1 else ('złożenia' if k < 5 else 'złożeń')}\n"
        f"(redukcja szumu ~{np.sqrt(k):.1f}×)",
    )
    for idx, (k, img) in enumerate(zip(steps, stacked_stages), start=1)
]

for ax, (img, title) in zip(axes.flat, panels):
    im = ax.imshow(
        img,
        extent=extent,
        origin="lower",
        cmap="twilight",
        vmin=-np.pi,
        vmax=np.pi,
    )
    ax.plot(x0 / 1000, y0 / 1000, "w+", markersize=9, label="Źródło")
    ax.set_title(title)
    ax.set_xlabel("Wschód [km]")
    ax.set_ylabel("Północ [km]")
    cbar = fig.colorbar(im, ax=ax, shrink=0.82, ticks=[-np.pi, 0, np.pi])
    cbar.ax.set_yticklabels(["$-\pi$", "0", "$\pi$"])
    cbar.set_label("Faza [rad]")

axes[0, 0].legend(loc="upper right")
plt.show()