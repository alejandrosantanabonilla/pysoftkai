# PySoftK-AI

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![RDKit](https://img.shields.io/badge/RDKit-cheminformatics-green.svg)](https://www.rdkit.org/)
[![MPI](https://img.shields.io/badge/MPI-parallel-orange.svg)](https://mpi4py.readthedocs.io/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19918677.svg)](https://doi.org/10.5281/zenodo.19918677)

**PySoftK-AI** is a high-performance, distributed computing framework designed to cluster and curate ultra-large chemical libraries (millions of SMILES strings) on commodity hardware or HPC clusters.

At its core is **DistriMinDBSCAN**, which combines sub-linear **MinHash Locality-Sensitive Hashing (LSH) Banding**, **Numba hardware-accelerated bitwise `POPCNT` Tanimoto verification**, and **MPI** parallelization. This two-stage retrieve-and-verify architecture eliminates the $\mathcal{O}(N^2)$ memory wall of traditional distance-matrix clustering (e.g., RDKit Butina) while preserving exact topological parity ($\text{ARI} = 1.00000$) with canonical $\mathcal{O}(N^2)$ DBSCAN.

This framework is built to construct maximally diverse chemical backbones that reduce frequency bias and stabilize training for Generative AI chemical language models (CLMs).

---

## 🚀 Key Features
- **Sub-Linear Scalability:** Clusters 5 million molecules in ~2.2 hours on 8 CPU cores without allocating an $\mathcal{O}(N^2)$ distance matrix.
- **Exact Bitwise Verification:** Pairs compact MinHash LSH signatures (e.g., $k=128$, $b=32$) with exact 64-bit `POPCNT` Tanimoto verification over 2048-bit Morgan (ECFP4) or MACCS fingerprints, eliminating LSH false-positive merges.
- **Distributed MPI Execution:** Scales seamlessly across multi-core workstations and distributed HPC nodes via `mpi4py`.
- **Automated Data Curation:** Splits input libraries into a non-redundant "Diverse Backbone" (`diverse_dataset.smi`) and a "Redundant Analogues" pool (`removed_duplicates.smi`).
- **Distributed DBCV Validation:** Computes the Density-Based Cluster Validation (DBCV) index in parallel across MPI ranks using exact bitwise Tanimoto mutual reachability.

---

## 🛠️ Installation

### Option 1: Conda + `pip` (Recommended)
Using Conda is recommended to manage the C-level dependencies required for MPI (`mpi4py`) and RDKit, followed by installing `pysoftkai` via `pyproject.toml`:

```bash
# 1. Clone the repository
git clone [https://github.com/alejandrosantanabonilla/pysoftkai.git](https://github.com/alejandrosantanabonilla/pysoftkai.git)
cd pysoftkai

# 2. Create and activate the Conda environment
conda env create -f environment.yml
conda activate distrimin-dbscan

# 3. Install the package via pyproject.toml
pip install .
