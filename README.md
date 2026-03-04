# PySoftK-AI 🧬

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![RDKit](https://img.shields.io/badge/RDKit-cheminformatics-green.svg)](https://www.rdkit.org/)
[![MPI](https://img.shields.io/badge/MPI-parallel-orange.svg)](https://mpi4py.readthedocs.io/)

**DistriMinDBSCAN** is a high-performance, distributed computing framework designed to cluster and curate ultra-large chemical libraries (e.g., millions of SMILES strings). 

By combining **MinHash** (Locality Sensitive Hashing) for dimensionality reduction, a custom vectorized **DBSCAN** algorithm, and **MPI** for parallel execution, this tool breaks the $O(N^2)$ memory bottleneck of traditional distance-matrix clustering (like the Butina algorithm).

This tool is specifically designed to curate "maximally diverse" chemical backbones to prevent mode collapse and embedding shock when training Generative AI models (like Transformers and Diffusion models) on combinatorial libraries.

---

## 🚀 Key Features
* **Linear Scalability:** Clusters millions of molecules in hours, not months. 
* **High-Fidelity Topology:** Uses dense 2048-bit MinHash signatures to preserve exact topological distinctions (e.g., distinguishing true isomers from structural analogues).
* **Distributed Map-Reduce:** Seamlessly scales across multiple CPU cores or entire HPC clusters using `mpi4py`.
* **Automated Data Curation:** Automatically splits your input library into a "Diverse Backbone" and a "Redundant Analogue" pool.
* **Robust Validation:** Computes the Calinski-Harabasz (CH) quality score using a memory-safe, distributed variance decomposition method.

---

## 🛠️ Installation

We highly recommend using Conda to manage the C-level dependencies required for MPI and RDKit.

**1. Clone the repository:**
```bash
git clone [https://github.com/YourUsername/DistriMinDBSCAN.git](https://github.com/YourUsername/DistriMinDBSCAN.git)
cd DistriMinDBSCAN
