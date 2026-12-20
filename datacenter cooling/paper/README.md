# Thermal–Hydraulic Analysis and Energy Optimization of Liquid Cooling

Manuscript and reproducible analysis for the comparison of direct-to-chip (DTC) and
single-phase immersion cooling for high-density AI data centers.

## Contents

| File | Purpose |
| --- | --- |
| `main.tex` | IEEEtran manuscript source |
| `main.pdf` | Compiled manuscript (3 pages) |
| `analysis.py` | Generates `rack.pdf`, `power.pdf`, `sensitivity.pdf`, `transient.pdf`, `architecture.pdf` and prints the key numbers |
| `analysis_ports.py` | Python port of the R and MATLAB scripts (R/MATLAB not required); writes `rack_R.pdf`, `transient_matlab.pdf` |
| `analysis.R` | Original R summary and rack plot (`rack_R.pdf`) |
| `analysis_mat.m` | Original MATLAB transient step response (`transient_matlab.pdf`) |
| `rack.pdf` | Repository-reported exhaust temperature profiles (Previous vs Retrofit) |
| `power.pdf` | Modelled auxiliary power vs IT load |
| `sensitivity.pdf` | Partial PUE sensitivity to capture fraction and pressure drop |
| `transient.pdf` | Illustrative component step responses |
| `architecture.pdf` | Conceptual cooling architectures and common heat rejection boundary |

## Reproducing

```bash
python analysis.py          # all five figures + console summary
python analysis_ports.py    # R/MATLAB-equivalent outputs
pdflatex main.tex           # run twice for cross-references
pdflatex main.tex
```

## Key numbers produced by `analysis.py`

- Mean retrofit-minus-baseline exhaust temperature difference: **1.133 K**
- DTC at 100 kW: 1.92 L/s, 0.295 kW pump, partial PUE **1.106**
- Immersion at 100 kW: 6.13 L/s, 0.283 kW pump, partial PUE **1.073**

## Scope

All liquid-cooling parameters in the model are illustrative and **not measured**.
The comparison is conditional on assumed heat capture, hydraulic resistance and
heat-rejection efficiency; no CFD, hardware validation or measured liquid-cooling
savings are claimed. The two air-cooling sessions are not controlled replicates.
