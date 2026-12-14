# B1 mini-project: signal recovery from undersampled Fourier components

Deadline: Wednesday noon, Week 1 Hilary Term, via Inspera (4 pages + AI declaration page).

## Who wrote what

| File | Author |
|---|---|
| `common.py` | AI-assisted (declared): brief's fft1c, test signal, data loading, reshaping, matrix wrapper |
| `test_recon.py`, `test_common.py` | AI-assisted (declared): property tests only, no implementation |
| everything else | me |

## Setup (Windows)

```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -v
```

Tests for functions in `recon.py` that still raise `NotImplementedError` are skipped.
