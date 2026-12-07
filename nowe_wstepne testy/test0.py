import matplotlib.pyplot as plt
import numpy as np

# 1. Parametry siatki przestrzennej (10 km x 10 km, rozdzielczość 100 m)
x = np.linspace(-5000, 5000, 100)
y = np.linspace(-5000, 5000, 100)
X, Y = np.meshgrid(x, y)

# 2. Syntetyczny sygnał deformacji: źródło Mogi zrzutowane na wektor LOS satelity
x0, y0 = 500.0, -300.0  # Położenie źródła [m]
depth = 1800.0  # Głębokość źródła [m]
peak_signal_mm = 3.0  # Maksymalna amplituda sygnału [mm] (słaby sygnał)

R = np.sqrt((X - x0) ** 2 + (Y - y0) ** 2 + depth**2)
# Składowe przemieszczenia (proporcjonalne do r/R^3 i d/R^3)
ux = (X - x0) / (R**3)
uy = (Y - y0) / (R**3)
uz = depth / (R**3)

# Wektor jednostkowy LOS (typowy przelot wstępujący: kąt padania 35°, azymut -10°)
inc = np.radians(35.0)
head = np.radians(-10.0)
los_e = -np.sin(inc) * np.cos(head)
los_n = np.sin(inc) * np.sin(head)
los_u = np.cos(inc)

# Rzutowanie na LOS i skalowanie do zadanej amplitudy w mm
signal_los = ux * los_e + uy * los_n + uz * los_u
signal_los = (signal_los / np.max(np.abs(signal_los))) * peak_signal_mm

# 3. Symulacja N = 30 zaszumionych interferogramów
rng = np.random.default_rng(seed=42)
n_events = 30
noise_std_mm = 8.0  # Odchylenie standardowe szumu (ponad 2.5x większe od sygnału)

# Generowanie stosu o wymiarach (30, 100, 100)
noise_cube = rng.normal(
    loc=0.0, scale=noise_std_mm, size=(n_events, *signal_los.shape)
)
interferograms = signal_los[np.newaxis, :, :] + noise_cube

# 4. Proste złożenie (stacking) - średnia arytmetyczna po osi zdarzeń
single_noisy = interferograms[0]
stacked_field = np.mean(interferograms, axis=0)

# Metryki SNR (stosunek szczytu sygnału do odchylenia standardowego szumu)
snr_single = peak_signal_mm / noise_std_mm
snr_stacked = peak_signal_mm / (noise_std_mm / np.sqrt(n_events))
print(f"Teoretyczny SNR pojedynczego interferogramu: {snr_single:.2f}")
print(
    f"Teoretyczny SNR po złożeniu {n_events} zdarzeń:  {snr_stacked:.2f} (wzrost"
    f" o sqrt({n_events}) = {np.sqrt(n_events):.2f}x)"
)

# 5. Wizualizacja wyników
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)

# Wspólna skala barwna dla uczciwego porównania amplitud
vmax = 12.0
titles = [
    f"1. Pure synthetic signal\n(max = {peak_signal_mm:.1f} mm)",
    (
        f"2. Single interferogram\n(noise $\\sigma$ = {noise_std_mm:.1f} mm,"
        f" SNR = {snr_single:.2f})"
    ),
    (
        f"3. Stack N = {n_events}\n(noise $\\sigma \\approx$"
        f" {noise_std_mm/np.sqrt(n_events):.1f} mm, SNR = {snr_stacked:.2f})"
    ),
]
fields = [signal_los, single_noisy, stacked_field]

for ax, field, title in zip(axes, fields, titles):
  im = ax.pcolormesh(
      X / 1000, Y / 1000, field, cmap="RdBu_r", vmin=-vmax, vmax=vmax
  )
  ax.set_title(title, fontsize=11)
  ax.set_xlabel("East [km]")
  ax.set_aspect("equal")

axes[0].set_ylabel("North [km]")
cbar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
cbar.set_label("LOS displacement [mm]", fontsize=11)

plt.show()