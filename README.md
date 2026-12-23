# afi-fab-airspace-design — Functional Airspace Block (FAB) Optimization & Benchmark (ICAO AFI)

[![Code License: MIT](https://img.shields.io/badge/Code_License-MIT-blue.svg)](LICENSE)
[![Benchmark Data: ODbL 1.0](https://img.shields.io/badge/Benchmark_Data-ODbL_1.0-green.svg)](fab/LISEZMOI_FAB.txt)
[![Flights: 1,101,271](https://img.shields.io/badge/ADS--B_Flights-1%2C101%2C271-orange.svg)](#benchmark-dataset-fab)
[![FIRs: 40 ICAO AFI](https://img.shields.io/badge/ICAO_AFI_FIRs-40-8A2BE2.svg)](#mathematical-formulation)

**Cross-midnight flight consolidation, Air Traffic Control (ATC) boundary handoff matrices ($D_{jj'}$, $T_{jj'}$), and combinatorial optimization heuristics for designing Functional Airspace Blocks (FABs) across all 40 ICAO AFI Flight Information Regions.**

> **Upstream Streaming Ingestion Pipeline:** Daily ADS-B extraction from raw multi-terabyte `adsb.lol globe_history` archives is maintained in [`cartel916/vols-afrique-traitement`](https://github.com/cartel916/vols-afrique-traitement).

---

## Overview

Fragmented national Flight Information Regions (FIRs) across the African continent generate heavy inter-center Air Traffic Control (ATC) coordination overhead. Consolidating contiguous FIRs into **Functional Airspace Blocks (FABs)** aims to internalize cross-border traffic flows while respecting upper-airspace cruise capacity ($C_k^{\max}$) and geographic area ($A_k^{\max}$) bounds.

This repository provides both:
1. **The full post-ingestion consolidation & matrix-construction suite** (`consolider.py`, `fab.py`, `complement_secteurs_D.py`, `tableur_afrique.py`, `web_data.py`).
2. **A ready-to-run Operations Research benchmark instance** (`fab/instance_fab.json`, `fab/*.csv`) built from **1,101,271 real flights** and **820,169 direct FIR→FIR handoffs**, paired with the reference greedy + adaptive relaxation + local-search solver (`fab_heuristique.py`) implementing and extending *Zombré, Olanweraju, Krykhtine & Mora-Camino (SBPO)*.

---

## Mathematical Formulation

Given $N_{\text{FIR}} = 40$ ICAO AFI FIRs with spherical areas $A_j$, cruise flight-kilometers $C_j = \sum_i d_{ij}$, spherical `0.025°` 8-neighborhood adjacency matrix $y_{jj'} \in \{0,1\}$, pairwise co-traversal matrix $D_{jj'}$ (distinct flights traversing both $j$ and $j'$), and direct consecutive ATC boundary handoff matrix $T_{jj'}$:

- **Total FIR pairwise interactions:**
  $$\text{NCFIR} = \sum_{j=1}^{N_{\text{FIR}}} \sum_{j' \neq j} D_{jj'} = 3\,434\,618$$
- **Residual inter-FAB adjacent interactions** for a partition $\{\text{FAB}_1, \dots, \text{FAB}_K\}$:
  $$\text{NCFAB} = \sum_{k=1}^{K} \sum_{j \in \text{FAB}_k} \sum_{j' \notin \text{FAB}_k,\, y_{jj'}=1} D_{jj'}, \qquad \rho = \frac{\text{NCFAB}}{\text{NCFIR}} \in [0, 1]$$
- **Physical ATC boundary handoff ratio:** fraction of the **820,169** direct FIR→FIR handoffs ($T_{jj'}$) occurring across distinct FABs, subject to contiguity ($y_{jj'}$), capacity ($\sum_{j \in \text{FAB}_k} C_j \le C_k^{\max}$), and area ($\sum_{j \in \text{FAB}_k} A_j \le A_k^{\max}$) constraints.

---

## Instant Benchmark Quickstart (< 1 second, zero external downloads)

The benchmark matrices in `fab/` are self-contained and run directly with Python 3 standard library:

```bash
git clone https://github.com/cartel916/afi-fab-airspace-design.git
cd afi-fab-airspace-design

# Run all 32 FAB assignment scenarios (K in {3, 5, 7, 9} hubs, variants a/b/c/d + local search)
python3 fab_heuristique.py --sans-cartes --sortie out_scenarios
```

Sample output:
```text
instance : 40 FIR, N_FLT = 1101271, NCFIR = 3,434,618, croisière : calculee
S1a   faisable   ρ = 0.048  NCFAB =   163,970  transferts entre FAB 0.083  tailles [1, 30, 9]
S2a   faisable   ρ = 0.113  NCFAB =   389,616  transferts entre FAB 0.181  tailles [16, 3, 6, 14, 1]
S3c   faisable   ρ = 0.158  NCFAB =   542,716  transferts entre FAB 0.312  tailles [3, 23, 2, 2, 8, 1, 1]
S4c   faisable   ρ = 0.245  NCFAB =   842,274  transferts entre FAB 0.471  tailles [1, 17, 1, 9, 3, 1, 1, 6, 1]
```

---

## Repository Modules & Benchmark Files

| Path | Description |
| :--- | :--- |
| `consolider.py` | Monthly-windowed consolidation engine: stitches flights split across 00:00 UTC, chains <3h airport turnarounds, reconciles VRS callsign routes & 3° approach slopes, bridges receiver coverage gaps along great-circle arcs, and classifies traffic flows. |
| `fab.py` | Computes exact FIR & sector co-traversal matrices ($D_{jj'}$, cruise-only $D_{jj'}^{\text{cruise}}$), direct ATC boundary handoff matrices ($T_{jj'}$ with `EXT`, `SOL`, `INC` states), hourly sector loads, and `instance_fab.json`. |
| `fab_heuristique.py` | Implements the greedy hub-seeded FAB assignment algorithm, capacity/area relaxation (`×1.1`), topology-preserving local search, and monthly $\rho$ stability analysis. |
| `complement_secteurs_D.py` | Sub-FIR ATC sector co-traversal & cartographic matrix analysis. |
| `tableur_afrique.py` / `web_data.py` | Multi-sheet analytical workbook exporter and interactive Web Atlas data generator. |
| `fab/instance_fab.json` | Complete machine-readable OR benchmark instance (40 ICAO AFI FIRs, areas, cruise km, $D$, $T$, $y$, candidate hubs). |
| `fab/D_fir.csv` · `fab/T_fir.csv` | $40 \times 40$ symmetric co-traversal matrix $D_{jj'}$ and asymmetric direct ATC handoff matrix $T_{jj'}$. |
| `fab/adjacence_fir.csv` · `fab/fir_frontieres.csv` | Binary FIR contiguity matrix $y_{jj'}$ and shared spherical grid boundary lengths (km). |
| `fab/charge_horaire_fir.csv` · `fab/secteur.csv` | Hourly UTC traffic load profiles across all 40 FIRs and sub-FIR ATC sector metadata. |
| `fab/LISEZMOI_FAB.txt` | Full French technical specification of every variable, boundary condition, and equation correspondence. |

---

## Citation

> Zombré, Olanweraju, Krykhtine, Mora-Camino, *"Designing extended air traffic control areas"*, Simpósio Brasileiro de Pesquisa Operacional (SBPO).

## License

- **Code:** [MIT License](LICENSE).
- **Benchmark Matrices (`fab/`):** **ODbL 1.0** (derived from [adsb.lol](https://adsb.lol) community ADS-B archives, © adsb.lol contributors).
