"""Quantum-physics example tables, generated on request from a fixed seed.

Each table has N_ROWS rows of data from a known law; optional Gaussian noise on the target with
standard deviation noise * RMS(target) (the SRBench convention). Same name, noise and seed give the
same table. These are made-up data for teaching, not measurements.
"""
import numpy as np
import pandas as pd

N_ROWS = 4000          # enough for PIR's noise-tolerant stage (>= 2,000 fitting rows)
SEED = 11
NOISE_LEVELS = (0.0, 0.001, 0.01, 0.1)

# name -> (button label, target column, hidden law, one-line note)
QUANTUM = {
    "photoelectric": ("Photoelectric effect", "K_eV",
                      "K = h*f - W  (h = 4.1357 eV per PHz)",
                      "Einstein 1905: the kinetic energy of emitted electrons grows linearly with light frequency."),
    "de_broglie": ("de Broglie wavelength", "wavelength",
                   "lambda = h/(m*v)  (scaled units)",
                   "Matter waves: a particle's wavelength is Planck's constant over its momentum."),
    "particle_box": ("Particle in a box", "E",
                     "E = n**2*h**2/(8*m*L**2)  (scaled units, n = 1..5)",
                     "Energy levels of a particle confined to a 1-D box grow as n squared."),
    "rydberg": ("Hydrogen lines (Rydberg)", "inv_lambda_per_um",
                "1/lambda = R*(1/n1**2 - 1/n2**2)  (R = 10.974 per um)",
                "Wavelengths of hydrogen's spectral lines, n2 > n1."),
    "planck": ("Planck radiation law", "B",
               "B = 119.1/(lambda**5*(exp(14388/(lambda*T)) - 1))  (lambda in um, T in K)",
               "Black-body spectrum, the start of quantum theory (1900)."),
    "compton": ("Compton scattering", "shift_pm",
                "d_lambda = 2.426*(1 - cos(theta))  (pm)",
                "X-ray wavelength shift after scattering off an electron at angle theta (radians)."),
    "bose_einstein": ("Bose-Einstein occupancy", "occupancy",
                      "n = 1/(exp(E/kT) - 1)",
                      "Mean number of bosons (e.g. photons) in a state of energy E."),
    "stefan_boltzmann": ("Stefan-Boltzmann law", "P_W",
                         "P = 5.670e-8*A*T**4",
                         "Power radiated by a black body of area A (m^2) at temperature T (K)."),
    "zeeman": ("Zeeman splitting", "dE_meV",
               "dE = g*muB*B  (muB = 0.05788 meV per T)",
               "Energy shift of an atomic level in a magnetic field B (tesla)."),
    "fermi_dirac": ("Fermi-Dirac occupancy", "occupancy",
                    "f = 1/(exp((E - mu)/kT) + 1)",
                    "Electron occupancy in a metal or semiconductor. PIR does not find this law "
                    "(the shift E - mu inside the exponential); an honest 'not found' example."),
}


def quantum_table(name: str, noise: float = 0.0, seed: int = SEED, n: int = N_ROWS) -> pd.DataFrame:
    if name not in QUANTUM:
        raise KeyError(name)
    if noise not in NOISE_LEVELS:
        raise ValueError(f"noise must be one of {NOISE_LEVELS}")
    rng = np.random.default_rng(seed)
    U = lambda a, b: rng.uniform(a, b, n)  # noqa: E731
    if name == "photoelectric":
        f, W = U(0.8, 2.5), U(1.5, 3.0)
        d = dict(freq_PHz=f, work_fn_eV=W, K_eV=4.135667 * f - W)
    elif name == "de_broglie":
        m, v = U(1, 10), U(1, 10)
        d = dict(mass=m, speed=v, wavelength=6.62607 / (m * v))
    elif name == "particle_box":
        k, M, L = rng.integers(1, 6, n).astype(float), U(0.5, 5), U(0.2, 2)
        d = dict(n=k, mass=M, L=L, E=0.376 * k ** 2 / (M * L ** 2))
    elif name == "rydberg":
        n1 = rng.integers(1, 4, n).astype(float)
        n2 = n1 + rng.integers(1, 5, n)
        d = dict(n1=n1, n2=n2, inv_lambda_per_um=10.97373 * (1 / n1 ** 2 - 1 / n2 ** 2))
    elif name == "planck":
        lam, T = U(0.3, 3.0), U(3000, 8000)
        d = dict(lambda_um=lam, T_K=T, B=119.1 / lam ** 5 / (np.exp(14387.8 / (lam * T)) - 1))
    elif name == "compton":
        th = U(0.1, 3.0)
        d = dict(theta_rad=th, shift_pm=2.42631 * (1 - np.cos(th)))
    elif name == "bose_einstein":
        E, kT = U(0.01, 0.3), U(0.01, 0.05)
        d = dict(E_eV=E, kT_eV=kT, occupancy=1 / (np.exp(E / kT) - 1))
    elif name == "stefan_boltzmann":
        A, T = U(0.5, 2.0), U(300, 1500)
        d = dict(area_m2=A, T_K=T, P_W=5.670374e-8 * A * T ** 4)
    elif name == "zeeman":
        g, B = U(1.0, 2.5), U(0.1, 2.0)
        d = dict(g=g, B_T=B, dE_meV=0.057884 * g * B)
    else:  # fermi_dirac
        mu, E, kT = U(0.2, 0.6), U(0.0, 1.0), U(0.02, 0.08)
        d = dict(E_eV=E, mu_eV=mu, kT_eV=kT, occupancy=1 / (np.exp((E - mu) / kT) + 1))
    df = pd.DataFrame(d)
    if noise:
        t = df.columns[-1]
        y = df[t].to_numpy()
        df[t] = y + rng.normal(0.0, noise * float(np.sqrt(np.mean(y ** 2))), n)
    return df
