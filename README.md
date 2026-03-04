# DistriMinDBSCAN 🧬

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
```

**2. Create the Conda environment:**
```bash
conda env create -f environment.yml
```

**3. Activate the environment:**
```bash
conda activate distrimin-dbscan
```

---

## 💻 Usage

DistriMinDBSCAN can be used directly from the command line or imported as a Python class into your own Cheminformatics pipelines.

### Option 1: Command Line Interface (CLI)
The script must be executed using `mpirun` or `mpiexec` to enable parallel processing.

**Basic Run (using 4 cores):**
```bash
mpirun -n 4 python distrimin_dbscan/distrimin_dbscan.py -i example_data/sample_10k.smi
```

**Advanced Run (Custom Hyperparameters):**
You can tune the fingerprint generation and DBSCAN parameters directly via the terminal:
```bash
mpirun -n 16 python distrimin_dbscan/distrimin_dbscan.py \
  -i my_massive_database.smi \
  --fp_type MORGAN \
  --fp_radius 3 \
  --fp_bits 2048 \
  --threshold 0.90 \
  --min_pts 10 \
  --batch_size 1024
```

**CLI Arguments:**
* `-i`, `--input`: Path to the input text file containing one SMILES string per line (Required).
* `--fp_type`: Fingerprint type to use (`MACCS` or `MORGAN`). Default: `MACCS`.
* `--threshold`: Jaccard similarity threshold for density reachability (0.0 to 1.0). Default: `0.95`.
* `--min_pts`: Minimum neighbors required to form a DBSCAN core point. Default: `5`.

---

### Option 2: Python API
You can import the `DistriMinDBSCAN` class into your own Python scripts or Jupyter Notebooks.

```python
from distrimin_dbscan.distrimin_dbscan import DistriMinDBSCAN

# Initialize the clustering model
model = DistriMinDBSCAN(
    fp_type='MORGAN', 
    threshold=0.92, 
    min_pts=5
)

# Run the distributed clustering pipeline
model.fit('example_data/sample_10k.smi')

# Access the final Calinski-Harabasz score
print(f"Cluster Quality Score: {model.ch_score}")

# Save the curated diverse SMILES and JSON maps to disk
model.save_results(
    keep_smi='my_diverse_set.smi', 
    removed_smi='my_duplicates.smi'
)
```

---

## 📊 Outputs
Upon successful completion, Rank 0 of the MPI communicator will generate the following files:

1. **`diverse_dataset.smi`**: The curated dataset. Contains all isolated "noise" molecules plus exactly one representative molecule from each identified cluster.
2. **`removed_duplicates.smi`**: The highly redundant analogues stripped from the main set.
3. **`cluster_results.json`**: A dictionary mapping each unique Cluster ID to the specific SMILES strings it contains.
4. **`cluster_histogram.png`**: A bar chart visualizing the population distribution of the top 10 largest clusters.

---

## 🧪 Running Tests
To ensure the environment is configured correctly and the core RDKit logic is functioning, run the included `pytest` suite:

```bash
pytest tests/
```

---

## 📖 Citation
If you use DistriMinDBSCAN in your research, please cite our paper:
*(Citation details will be updated upon publication)*

## 📄 License
This project is licensed under the MIT License - see the `LICENSE` file for details.
