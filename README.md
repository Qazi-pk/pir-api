---
title: PIR formula finder
emoji: 🔬
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 8000
pinned: false
license: mit
short_description: Find a closed-form formula in a CSV with PIR 3.12.0
---

# pir-api

A small web service around [PIR](https://github.com/Qazi-pk/physics-engine), an open-source
symbolic-regression engine (DOI [10.5281/zenodo.23460310](https://doi.org/10.5281/zenodo.23460310), all versions).
Upload a CSV, name the column to explain, and get back a closed-form formula, which stage of
PIR found it, and its accuracy (R²) on rows held out from fitting.

## Run

With Docker:

```bash
docker build -t pir-api .
docker run -p 8000:8000 pir-api
```

Without Docker (Python 3.10+):

```bash
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Then open <http://localhost:8000> for the upload page, or <http://localhost:8000/docs> for the API.

The page reads the column names from your file and lets you pick the one to explain; every other
column is used as an input. Four example buttons (pendulum, thin lens, gravity, radioactive decay)
load made-up data generated from a known law, so you can see what a correct answer looks like.

## API

`POST /fit` — multipart form:

| field | meaning |
|---|---|
| `file` | CSV with a header row; numeric columns only |
| `target` | name of the column to explain |
| `gates` | `all` (default), `none`, `rational`, `exp` or `noisy` |

```bash
curl -F file=@data.csv -F target=QT http://localhost:8000/fit
```

Example response (QT interval vs RR interval, synthetic data):

```json
{"formula": "420.043*RR**(1/3)", "found_by": "noisy", "r2_heldout_rows": 0.9616,
 "law_found": true, "rows_used": 2000, "fit_seconds": 2.3, "pir_engine": "3.12.0"}
```

`formula` has constants rounded to 6 significant figures; `formula_full_precision` is the unrounded model.

`GET /examples/{name}.csv` returns an example table (`pendulum`, `lens`, `gravity`, `decay`).

### Quantum-physics examples (new in 0.8.0)

Ten tables generated from known laws (4,000 rows, fixed seed; `app/quantum.py`), with optional
noise on the target: `GET /examples/{name}.csv?noise=0.01` (noise 0, 0.001, 0.01 or 0.1; standard
deviation = noise x RMS of the target). Names: `photoelectric`, `de_broglie`, `particle_box`,
`rydberg`, `planck`, `compton`, `bose_einstein`, `stefan_boltzmann`, `zeeman`, `fermi_dirac`.

What PIR 3.12.0 returns on exactly these tables (checked once, 15 Dec 2026):

| Example | no noise | 0.1% | 1% | 10% |
|---|---|---|---|---|
| Photoelectric effect, K = hf - W | right | right | right | right form, constants 2-5% off |
| de Broglie, h/(mv) | right | right | right | right |
| Particle in a box, n²h²/(8mL²) | right | right | right | right |
| Rydberg, R(1/n1² - 1/n2²) | right | right | right | wrong formula (R² 0.977) |
| Planck radiation law | right | not found | not found | wrong formula (R² 0.988) |
| Compton shift, λc(1 - cos θ) | right | right | right | wrong formula (R² 0.968) |
| Bose-Einstein, 1/(exp(E/kT) - 1) | right | right | wrong formula (R² 0.986) | wrong formula (R² 0.984) |
| Stefan-Boltzmann, σAT⁴ | right | right | right | right |
| Zeeman, g μB B | right | right | right | right |
| Fermi-Dirac, 1/(exp((E-μ)/kT) + 1) | not found | not found | not found | not found |

"Right" includes equivalent forms (e.g. Compton as 2λc sin²(θ/2)). Two lessons: with noise, a
formula with a high held-out R² can still be the wrong law; and results depend on the data drawn
(with another random draw, Planck's law was found at 0.1% to 10% noise). Fermi-Dirac is a law PIR
cannot express yet (a shift inside the exponential).

`GET /health` returns the service and engine versions.

Limits: 5 MB upload, at most 8 input columns; tables over 20,000 rows are subsampled
(seeded). 25% of rows are held out to report accuracy.

## What the answer means

The formula is a **candidate**. R² on held-out rows says how well it predicts data it was not
fitted on; it does not prove a physical law. `found_by` tells you which part of PIR produced it:
`engine` (the main search), `separability` (a product of simpler parts, solved separately;
new in 3.8; since 3.9 also for targets that change sign and for root or sin/cos factors),
one of the fallback gates `rational`, `exp`, `noisy`, or `noise_tolerant` (new in 3.10: for
noisy data, a formula whose exponents and ratios are snapped to simple fractions and checked
on held-out rows; it needs at least 2,000 fitting rows, so a table of about 2,700 rows or more),
or `composition` (new in 3.11: a monomial times one function of a monomial, such as tanh,
1/(exp(u)-1), sin² or 1/(1+u), for exact data; on noisy data these forms are tried inside the
noise-tolerant stage and reported as `noise_tolerant`), `sum_terms` (new in 3.12: an exact sum
of 2 to 4 monomials, in y or y²) or `dim_groups` (new in 3.12: an exact law found through
dimensionless groups estimated from the data); both need about 2,700 rows or more and positive inputs
(see the PIR README on the [noise-tolerant stage](https://github.com/Qazi-pk/physics-engine#noise-tolerant-stage-new-in-310)
the [composition family](https://github.com/Qazi-pk/physics-engine#composition-family-new-in-311)
and the [3.12 settings](https://github.com/Qazi-pk/physics-engine#sums-dimensionless-groups-and-root-forms-new-in-312)).

PIR's safeguard (new in 3.7) is always on here. If no formula fits clearly better than a
straight line, the answer is a linear model (`found_by: "linear_fallback"`) or just the
average (`"mean_fallback"`), and `law_found` is `false`: PIR found no simple law in your data.
That is an honest answer, not an error.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q tests
```

## License

MIT. Parts of this code were written with AI assistance (Claude, Anthropic); the author reviewed and tested it.
