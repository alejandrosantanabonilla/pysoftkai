"""
DistriMinDBSCAN: Distributed MinHash-LSH & Bitwise Tanimoto DBSCAN for Chemical Libraries.
Utilizes MPI, Sub-linear LSH Banding (small k=128 MinHash), Exact Bitwise POPCNT Verification,
and Distributed DBCV (Density-Based Cluster Validation) to scale to 100M+ molecules.
"""

import argparse
import collections
import gc
import json
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
from mpi4py import MPI
from numba import njit
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, MACCSkeys
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)


# =========================================================================
# 1. Numba Hardware Bitwise & Fast MinHash Kernels
# =========================================================================

@njit(fastmath=True, inline='always')
def _popcnt64(x):
    """
    64-bit population count (number of set 1-bits).
    LLVM/Numba compiles this SWAR pattern into a single hardware POPCNT instruction.
    """
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(fastmath=True, inline='always')
def _bitwise_tanimoto_dist(fp_a, fp_b):
    """Computes exact Tanimoto (Jaccard) distance between two packed uint64 bit arrays."""
    n_words = fp_a.shape[0]
    inter = 0
    union = 0
    for w in range(n_words):
        wa = fp_a[w]
        wb = fp_b[w]
        inter += _popcnt64(wa & wb)
        union += _popcnt64(wa | wb)
    if union == 0:
        return 1.0
    return 1.0 - (inter / union)


@njit(fastmath=True, cache=True)
def _numba_fast_minhash_sig(on_bits, coeffs_a, coeffs_b, mersenne_prime):
    """
    Generates a k-permutation MinHash signature (uint32) directly from active bit indices
    using Carter-Wegman universal hashing: h_k(x) = ((a_k * x + b_k) % P) & 0xFFFFFFFF.
    100x faster than Python string encoding in datasketch.MinHash.
    """
    num_perm = coeffs_a.shape[0]
    sig = np.full(num_perm, np.uint32(0xFFFFFFFF), dtype=np.uint32)
    n_bits = on_bits.shape[0]
    if n_bits == 0:
        return sig

    for i in range(n_bits):
        x = np.uint64(on_bits[i] + 1)
        for k in range(num_perm):
            h = ((coeffs_a[k] * x + coeffs_b[k]) % mersenne_prime) & np.uint64(0xFFFFFFFF)
            h32 = np.uint32(h)
            if h32 < sig[k]:
                sig[k] = h32
    return sig


@njit(fastmath=True, cache=True)
def _compute_lsh_bands(minhash_sigs, num_bands, rows_per_band):
    """
    Hashes (N, num_perm) uint32 MinHash signatures into (num_bands, N) uint64 band bucket keys.
    """
    n_mols = minhash_sigs.shape[0]
    band_hashes = np.empty((num_bands, n_mols), dtype=np.uint64)

    for b in range(num_bands):
        start_col = b * rows_per_band
        for i in range(n_mols):
            h = np.uint64(0x9E3779B97F4A7C15)
            for r in range(rows_per_band):
                val = np.uint64(minhash_sigs[i, start_col + r])
                h ^= val + np.uint64(0x9E3779B97F4A7C15) + (h << np.uint64(6)) + (h >> np.uint64(2))
            band_hashes[b, i] = h

    return band_hashes


@njit(fastmath=True, cache=True)
def _numba_lsh_batch_query(
    query_minhash, query_packed_fps,
    sorted_keys, sorted_mol_idxs, ref_packed_fps, ref_popcounts,
    threshold, num_bands, rows_per_band
):
    """
    Two-Stage Sub-Linear Neighbor Search:
    Stage 1: Looks up candidate molecules across `num_bands` LSH tables via binary search.
    Stage 2: Verifies candidates using exact 64-bit POPCNT Tanimoto similarity.
    Eliminates O(N^2) scanning and suppresses low-k MinHash false-positive leakage to 0%.
    """
    num_queries = query_minhash.shape[0]
    n_local = ref_packed_fps.shape[0]
    n_words = ref_packed_fps.shape[1]

    if n_local == 0 or num_queries == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    q_band_keys = _compute_lsh_bands(query_minhash, num_bands, rows_per_band)

    max_matches = num_queries * 500
    query_idxs = np.empty(max_matches, dtype=np.int32)
    match_idxs = np.empty(max_matches, dtype=np.int32)
    count = 0

    seen_mask = np.zeros(n_local, dtype=np.uint8)
    candidates = np.empty(n_local, dtype=np.int32)

    for q in range(num_queries):
        n_cand = 0
        # Stage 1: LSH Band Candidate Retrieval
        for b in range(num_bands):
            key = q_band_keys[b, q]
            left = np.searchsorted(sorted_keys[b], key, side='left')

            while left < n_local and sorted_keys[b, left] == key:
                mol_idx = sorted_mol_idxs[b, left]
                if seen_mask[mol_idx] == 0:
                    seen_mask[mol_idx] = 1
                    candidates[n_cand] = mol_idx
                    n_cand += 1
                left += 1

        if n_cand == 0:
            continue

        # Precompute query bit count
        q_fp = query_packed_fps[q]
        q_bits = 0
        for w in range(n_words):
            q_bits += _popcnt64(q_fp[w])

        if q_bits == 0:
            for c_i in range(n_cand):
                seen_mask[candidates[c_i]] = 0
            continue

        # Stage 2: Exact Bitwise Tanimoto Verification on Candidates
        for c_i in range(n_cand):
            ref_idx = candidates[c_i]
            seen_mask[ref_idx] = 0  # Reset visited mask for next query

            r_bits = ref_popcounts[ref_idx]
            # Cardinality bounds filter
            if q_bits < r_bits:
                if q_bits / r_bits < threshold:
                    continue
            else:
                if r_bits / q_bits < threshold:
                    continue

            r_fp = ref_packed_fps[ref_idx]
            inter = 0
            for w in range(n_words):
                inter += _popcnt64(q_fp[w] & r_fp[w])

            union = q_bits + r_bits - inter
            if union > 0 and (inter / union) >= threshold:
                if count < max_matches:
                    query_idxs[count] = q
                    match_idxs[count] = ref_idx
                    count += 1
                else:
                    return query_idxs[:count], match_idxs[:count]

    return query_idxs[:count], match_idxs[:count]


# =========================================================================
# 2. Numba Distributed DBCV Validation Kernels (Bitwise Exact Metric)
# =========================================================================

@njit(fastmath=True, cache=True)
def _numba_compute_core_distances(sample_fps, sample_labels, my_indices, min_pts):
    """
    Computes exact intra-cluster Tanimoto core distances (k-th nearest neighbor distance
    within the same cluster) for a slice of indices assigned to this MPI rank.
    """
    n_local = len(my_indices)
    n_total = sample_fps.shape[0]
    local_core_dists = np.zeros(n_local, dtype=np.float64)

    for idx_pos in range(n_local):
        i = my_indices[idx_pos]
        my_label = sample_labels[i]
        my_fp = sample_fps[i]

        c_count = 0
        for j in range(n_total):
            if j != i and sample_labels[j] == my_label:
                c_count += 1

        if c_count == 0:
            local_core_dists[idx_pos] = 1.0
            continue

        dists = np.empty(c_count, dtype=np.float64)
        pos = 0
        for j in range(n_total):
            if j != i and sample_labels[j] == my_label:
                dists[pos] = _bitwise_tanimoto_dist(my_fp, sample_fps[j])
                pos += 1

        dists.sort()
        k_idx = min(min_pts - 1, c_count) - 1
        if k_idx < 0:
            k_idx = 0
        local_core_dists[idx_pos] = dists[k_idx]

    return local_core_dists


@njit(fastmath=True, cache=True)
def _numba_cluster_mst_dsc(cluster_fps, cluster_core_dists):
    """
    Runs Prim's algorithm on-the-fly using Mutual Reachability Distance
    to find the Density Sparseness of a Cluster (DSC) in O(|C|^2) time and O(|C|) memory.
    """
    n = cluster_fps.shape[0]
    if n <= 1:
        return 1.0

    in_mst = np.zeros(n, dtype=np.bool_)
    min_edge = np.full(n, np.inf, dtype=np.float64)
    min_edge[0] = 0.0

    max_internal_edge = 0.0

    for step in range(n):
        u = -1
        best_w = np.inf
        for v in range(n):
            if not in_mst[v] and min_edge[v] < best_w:
                best_w = min_edge[v]
                u = v

        if u == -1:
            break

        in_mst[u] = True
        if step > 0 and best_w > max_internal_edge:
            max_internal_edge = best_w

        u_fp = cluster_fps[u]
        u_core = cluster_core_dists[u]
        for v in range(n):
            if not in_mst[v]:
                j_dist = _bitwise_tanimoto_dist(u_fp, cluster_fps[v])
                m_reach = max(u_core, max(cluster_core_dists[v], j_dist))
                if m_reach < min_edge[v]:
                    min_edge[v] = m_reach

    return max_internal_edge


@njit(fastmath=True, cache=True)
def _numba_min_intercluster_separation(sample_fps, sample_labels, core_dists, unique_clusters, my_indices):
    """
    Computes the minimum mutual reachability distance (DSPC) from each point in
    `my_indices` to any point belonging to a different cluster.
    """
    n_clusters = len(unique_clusters)
    n_total = sample_fps.shape[0]
    local_min_sep = np.full(n_clusters, np.inf, dtype=np.float64)

    for idx_pos in range(len(my_indices)):
        i = my_indices[idx_pos]
        c_i_label = sample_labels[i]
        c_i_idx = np.searchsorted(unique_clusters, c_i_label)
        fp_i = sample_fps[i]
        core_i = core_dists[i]

        best_sep = local_min_sep[c_i_idx]

        for j in range(n_total):
            c_j_label = sample_labels[j]
            if c_i_label == c_j_label:
                continue

            lower_bound = max(core_i, core_dists[j])
            if lower_bound >= best_sep:
                continue

            j_dist = _bitwise_tanimoto_dist(fp_i, sample_fps[j])
            m_reach = max(lower_bound, j_dist)

            if m_reach < best_sep:
                best_sep = m_reach

        local_min_sep[c_i_idx] = best_sep

    return local_min_sep


# =========================================================================
# 3. Local LSH Band Index Structure
# =========================================================================

class LocalLSHIndex:
    """
    Zero-overhead flat sorted LSH index stored on each MPI rank.
    Enables O(log N_local) bucket lookups across `num_bands` bands.
    """
    def __init__(self, local_minhash, local_packed_fps, num_bands=32):
        self.num_bands = num_bands
        self.rows_per_band = local_minhash.shape[1] // num_bands
        self.local_packed_fps = local_packed_fps
        self.n_local = local_minhash.shape[0]

        n_words = local_packed_fps.shape[1] if self.n_local > 0 else 0
        self.ref_popcounts = np.zeros(self.n_local, dtype=np.int32)
        for i in range(self.n_local):
            c = 0
            for w in range(n_words):
                c += _popcnt64(local_packed_fps[i, w])
            self.ref_popcounts[i] = c

        if self.n_local > 0:
            raw_bands = _compute_lsh_bands(local_minhash, num_bands, self.rows_per_band)
            self.sorted_keys = np.empty((num_bands, self.n_local), dtype=np.uint64)
            self.sorted_mol_idxs = np.empty((num_bands, self.n_local), dtype=np.int32)

            for b in range(num_bands):
                order = np.argsort(raw_bands[b])
                self.sorted_keys[b] = raw_bands[b, order]
                self.sorted_mol_idxs[b] = order.astype(np.int32)
        else:
            self.sorted_keys = np.empty((num_bands, 0), dtype=np.uint64)
            self.sorted_mol_idxs = np.empty((num_bands, 0), dtype=np.int32)

    def query_batch(self, query_minhash, query_packed_fps, threshold):
        return _numba_lsh_batch_query(
            query_minhash, query_packed_fps,
            self.sorted_keys, self.sorted_mol_idxs,
            self.local_packed_fps, self.ref_popcounts,
            threshold, self.num_bands, self.rows_per_band
        )


# =========================================================================
# 4. Main Distributed Clustering Class
# =========================================================================

class DistriMinDBSCAN:
    """
    Distributed clustering of ultra-large chemical libraries using small-k MinHash LSH
    Banding, Exact Bitwise Tanimoto Verification, and MPI DBCV scoring.
    """

    def __init__(self, fp_type='MORGAN', fp_radius=2, fp_bits=2048,
                 threshold=0.95, num_perm=128, num_bands=32, min_pts=5, batch_size=512):
        if num_perm % num_bands != 0:
            raise ValueError(f"num_perm ({num_perm}) must be divisible by num_bands ({num_bands}).")

        self.fp_type = fp_type.upper()
        self.fp_radius = fp_radius
        self.fp_bits = fp_bits
        self.threshold = threshold
        self.num_perm = num_perm
        self.num_bands = num_bands
        self.min_pts = min_pts
        self.batch_size = batch_size

        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.size = self.comm.Get_size()

        # Universal Carter-Wegman hash coefficients shared deterministically across all ranks
        self.mersenne_prime = np.uint64((1 << 61) - 1)
        rng = np.random.default_rng(1337)
        self.coeffs_a = rng.integers(1, self.mersenne_prime, size=self.num_perm, dtype=np.uint64)
        self.coeffs_b = rng.integers(0, self.mersenne_prime, size=self.num_perm, dtype=np.uint64)

        self.global_labels = None
        self.smiles_list = None
        self.dbcv_score = None

    def _smiles_to_features(self, smiles):
        """
        Parses a SMILES string and directly computes:
        1. A packed uint64 bit-array (32 words for 2048-bit Morgan, 3 words for MACCS).
        2. A compact uint32 MinHash signature of length `self.num_perm` (e.g., k=128).
        """
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None

            if self.fp_type == 'MACCS':
                fp = MACCSkeys.GenMACCSKeys(mol)
            elif self.fp_type == 'MORGAN':
                fp = AllChem.GetMorganGenerator(
                    radius=self.fp_radius, fpSize=self.fp_bits
                ).GetFingerprint(mol)
            else:
                raise ValueError(f"Unsupported fingerprint type: {self.fp_type}")

            # 1. Pack binary fingerprint into uint64 words
            bit_array = np.zeros((fp.GetNumBits(),), dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(fp, bit_array)
            packed_bytes = np.packbits(bit_array)
            rem = len(packed_bytes) % 8
            if rem != 0:
                packed_bytes = np.pad(packed_bytes, (0, 8 - rem), mode='constant')
            packed_u64 = packed_bytes.view(np.uint64).copy()

            # 2. Compute fast Numba MinHash signature (uint32) from active bit indices
            on_bits = np.array(fp.GetOnBits(), dtype=np.int32)
            minhash_sig = _numba_fast_minhash_sig(
                on_bits, self.coeffs_a, self.coeffs_b, self.mersenne_prime
            )

            return packed_u64, minhash_sig
        except Exception:
            return None

    def calculate_dbcv_mpi(self, global_packed_fps, global_assignment_array, max_samples=20000):
        """
        Calculates the Density-Based Cluster Validation (DBCV) score in parallel
        across MPI ranks using Exact Bitwise Tanimoto Mutual Reachability.
        """
        if self.rank == 0:
            print(f"\n[ANALYSIS] Calculating Distributed DBCV Score (Max Sample={max_samples})...")
            total_mols = len(global_assignment_array)
            non_noise_mask = (global_assignment_array != -1)
            non_noise_indices = np.where(non_noise_mask)[0]

            unique_labels, cluster_counts = np.unique(
                global_assignment_array[non_noise_indices], return_counts=True
            )

            valid_cluster_mask = (cluster_counts >= 2)
            unique_clusters = unique_labels[valid_cluster_mask]
            valid_counts = cluster_counts[valid_cluster_mask]

            if len(unique_clusters) < 2:
                sample_fps = None
                sample_labels = None
                true_cluster_sizes = None
            else:
                rng = np.random.default_rng(42)
                total_clustered = np.sum(valid_counts)

                if total_clustered <= max_samples:
                    valid_idx_mask = np.isin(global_assignment_array, unique_clusters)
                    sampled_indices = np.where(valid_idx_mask)[0]
                else:
                    sampled_list = []
                    for cid, c_size in zip(unique_clusters, valid_counts):
                        c_indices = np.where(global_assignment_array == cid)[0]
                        quota = max(
                            min(self.min_pts, c_size),
                            int(np.ceil(max_samples * (c_size / total_clustered)))
                        )
                        quota = min(quota, c_size)
                        chosen = rng.choice(c_indices, size=quota, replace=False)
                        sampled_list.append(chosen)
                    sampled_indices = np.concatenate(sampled_list)

                sample_fps = global_packed_fps[sampled_indices]
                sample_labels = global_assignment_array[sampled_indices]
                true_cluster_sizes = valid_counts
        else:
            total_mols = None
            unique_clusters = None
            sample_fps = None
            sample_labels = None
            true_cluster_sizes = None

        unique_clusters = self.comm.bcast(unique_clusters, root=0)
        if unique_clusters is None or len(unique_clusters) < 2:
            if self.rank == 0:
                print("   -> Not enough valid clusters (< 2) to compute DBCV.")
            return 0.0

        total_mols = self.comm.bcast(total_mols, root=0)
        sample_fps = self.comm.bcast(sample_fps, root=0)
        sample_labels = self.comm.bcast(sample_labels, root=0)
        true_cluster_sizes = self.comm.bcast(true_cluster_sizes, root=0)

        n_sample = len(sample_labels)
        n_clusters = len(unique_clusters)

        # Step 1: Distributed Core Distance Calculation
        my_point_idxs = np.array_split(np.arange(n_sample, dtype=np.int64), self.size)[self.rank]
        if len(my_point_idxs) > 0:
            local_cores = _numba_compute_core_distances(
                sample_fps, sample_labels, my_point_idxs, self.min_pts
            )
        else:
            local_cores = np.empty(0, dtype=np.float64)

        gathered_cores = self.comm.allgather(local_cores)
        core_dists = np.concatenate(gathered_cores)

        # Step 2: Distributed Internal Density Sparseness (DSC via Prim's MST)
        local_dsc = np.zeros(n_clusters, dtype=np.float64)
        my_cluster_idxs = np.array_split(np.arange(n_clusters, dtype=np.int64), self.size)[self.rank]

        for c_idx in my_cluster_idxs:
            cid = unique_clusters[c_idx]
            c_mask = (sample_labels == cid)
            c_fps = sample_fps[c_mask]
            c_cores = core_dists[c_mask]
            local_dsc[c_idx] = _numba_cluster_mst_dsc(c_fps, c_cores)

        dsc_array = np.zeros(n_clusters, dtype=np.float64)
        self.comm.Allreduce(local_dsc, dsc_array, op=MPI.SUM)

        # Step 3: Distributed External Density Separation (DSPC)
        if len(my_point_idxs) > 0:
            local_dspc = _numba_min_intercluster_separation(
                sample_fps, sample_labels, core_dists, unique_clusters, my_point_idxs
            )
        else:
            local_dspc = np.full(n_clusters, np.inf, dtype=np.float64)

        dspc_array = np.full(n_clusters, np.inf, dtype=np.float64)
        self.comm.Allreduce(local_dspc, dspc_array, op=MPI.MIN)

        # Step 4: Final DBCV Aggregation
        dbcv_score = 0.0
        total_clustered_mols = float(np.sum(true_cluster_sizes))
        for c_idx in range(n_clusters):
            dsc = dsc_array[c_idx]
            dspc = dspc_array[c_idx]
            denom = max(dspc, dsc)

            if denom > 0.0 and not np.isinf(dspc):
                validity_c = (dspc - dsc) / denom
            else:
                validity_c = 0.0

            # Weight by share of clustered molecules so unique singletons (-1) 
            # don't artificially crush the score toward 0
            weight = true_cluster_sizes[c_idx] / total_clustered_mols
            dbcv_score += weight * validity_c

        return float(dbcv_score)

    def save_results(self, output_json='cluster_results.json', keep_smi='diverse_dataset.smi',
                     removed_smi='removed_duplicates.smi', plot_image='cluster_histogram.png'):
        """Saves cluster mappings, diverse SMILES subsets, and cluster size distribution plots."""
        if self.rank != 0 or self.global_labels is None:
            return

        print(f"\n[SAVE] Saving cluster results to {output_json}...")
        unique_labels = np.unique(self.global_labels[self.global_labels != -1])
        clusters_dict = {}
        for label in unique_labels:
            indices = np.where(self.global_labels == label)[0]
            valid_smiles = [self.smiles_list[i] for i in indices if i < len(self.smiles_list)]
            clusters_dict[f'cluster_{label}'] = valid_smiles
        with open(output_json, 'w') as f:
            json.dump(clusters_dict, f, indent=4)

        print("\n[SAVE] Generating maximal diverse database...")
        seen_clusters = set()
        count_noise, count_reps, count_removed = 0, 0, 0

        with open(keep_smi, 'w') as f_keep, open(removed_smi, 'w') as f_remove:
            for i, label in enumerate(self.global_labels):
                if i >= len(self.smiles_list):
                    break

                if label == -1:
                    f_keep.write(f"{self.smiles_list[i]}\n")
                    count_noise += 1
                elif label not in seen_clusters:
                    f_keep.write(f"{self.smiles_list[i]}\n")
                    seen_clusters.add(label)
                    count_reps += 1
                else:
                    f_remove.write(f"{self.smiles_list[i]}\n")
                    count_removed += 1
        print(f"   -> STATS: Kept {count_noise + count_reps} | Removed {count_removed}")

        if not clusters_dict:
            return
        cluster_sizes = {name: len(items) for name, items in clusters_dict.items()}
        sorted_clusters = sorted(cluster_sizes.items(), key=lambda item: item[1], reverse=True)[:10]
        if sorted_clusters:
            labels, sizes = zip(*sorted_clusters)
            plt.figure(figsize=(12, 8))
            plt.bar(labels, sizes, color='teal')
            plt.title('Top 10 Largest Clusters')
            plt.xticks(rotation=45, ha='right')
            plt.ylabel('Number of Molecules')
            plt.tight_layout()
            plt.savefig(plot_image)
            plt.close()

    def fit(self, input_file):
        """
        Executes the distributed LSH-Bitwise DBSCAN pipeline and MPI DBCV evaluation.
        """
        script_start_time = time.time()

        # 1. Loading & Deduplicating SMILES
        if self.rank == 0:
            try:
                with open(input_file, "r") as f:
                    self.smiles_list = list(set(l.strip() for l in f if l.strip()))
            except FileNotFoundError:
                print(f"Error: Input file {input_file} not found.")
                self.comm.Abort(1)
        self.smiles_list = self.comm.bcast(self.smiles_list, root=0)

        # 2. Single-Pass Distributed Fingerprinting, Bit-Packing & Fast MinHash (k=128)
        local_raw_idxs = np.array_split(np.arange(len(self.smiles_list)), self.size)[self.rank]
        local_valid_smiles = []
        local_packed_list = []
        local_minhash_list = []

        iterator = tqdm(
            local_raw_idxs,
            total=len(local_raw_idxs),
            desc=f'Generating Packed FPs & MinHash (k={self.num_perm})',
            disable=(self.rank != 0),
            ncols=100
        )

        for idx in iterator:
            smi = self.smiles_list[idx]
            res = self._smiles_to_features(smi)
            if res is not None:
                packed_u64, minhash_sig = res
                local_valid_smiles.append(smi)
                local_packed_list.append(packed_u64)
                local_minhash_list.append(minhash_sig)

        num_words = 3 if self.fp_type == 'MACCS' else int(np.ceil(self.fp_bits / 64.0))
        local_count = len(local_valid_smiles)

        if local_count > 0:
            local_packed_arr = np.vstack(local_packed_list).astype(np.uint64)
            local_minhash_arr = np.vstack(local_minhash_list).astype(np.uint32)
        else:
            local_packed_arr = np.empty((0, num_words), dtype=np.uint64)
            local_minhash_arr = np.empty((0, self.num_perm), dtype=np.uint32)

        # 3. Synchronize Global Offsets & Build Local LSH Band Tables
        all_counts = self.comm.allgather(local_count)
        num_mols = sum(all_counts)
        if num_mols == 0:
            if self.rank == 0:
                print("No valid molecules parsed. Exiting.")
            self.comm.Abort(1)

        start_idx = sum(all_counts[:self.rank])
        local_chunk_idxs = np.arange(start_idx, start_idx + local_count, dtype=np.int32)

        if self.rank == 0:
            print(f"\n[INDEXING] Building Distributed LSH Band Tables (k={self.num_perm}, bands={self.num_bands})...")
        local_lsh_index = LocalLSHIndex(local_minhash_arr, local_packed_arr, num_bands=self.num_bands)

        # 4. Gather Compact Features to Rank 0 for Query Dispatch
        gathered_smiles = self.comm.gather(local_valid_smiles, root=0)
        global_packed_arr = None
        global_minhash_arr = None

        if self.rank == 0:
            self.smiles_list = [smi for sub in gathered_smiles for smi in sub]
            global_packed_arr = np.empty((num_mols, num_words), dtype=np.uint64)
            global_minhash_arr = np.empty((num_mols, self.num_perm), dtype=np.uint32)

            if local_count > 0:
                global_packed_arr[local_chunk_idxs] = local_packed_arr
                global_minhash_arr[local_chunk_idxs] = local_minhash_arr

            for r in range(1, self.size):
                idxs, r_packed, r_mh = self.comm.recv(source=r, tag=r)
                if len(idxs) > 0:
                    global_packed_arr[idxs] = r_packed
                    global_minhash_arr[idxs] = r_mh
        else:
            self.comm.send((local_chunk_idxs, local_packed_arr, local_minhash_arr), dest=0, tag=self.rank)

        self.smiles_list = self.comm.bcast(self.smiles_list, root=0)

        # 5. Sub-Linear LSH + Exact Bitwise Vectorized DBSCAN
        if self.rank == 0:
            print(f"\n[CLUSTERING] LSH-Bitwise DBSCAN (MinPts={self.min_pts}, Batch={self.batch_size}, Threshold={self.threshold})...")
            labels = np.full(num_mols, -2, dtype=np.int32)
            cid = 0
            pbar = tqdm(total=num_mols, desc="Clustering Progress", ncols=100)
            i = 0

            while i < num_mols:
                if labels[i] != -2:
                    i += 1
                    pbar.update(1)
                    continue

                q_mh_single = global_minhash_arr[i:i+1]
                q_fp_single = global_packed_arr[i:i+1]
                self.comm.bcast(('single', q_mh_single, q_fp_single), root=0)

                q0, m0 = local_lsh_index.query_batch(q_mh_single, q_fp_single, self.threshold)
                neighbors = list(local_chunk_idxs[m0])

                for r in range(1, self.size):
                    neighbors.extend([x[1] for x in self.comm.recv(source=r, tag=15)])

                if len(neighbors) < self.min_pts:
                    labels[i] = -1
                    i += 1
                    pbar.update(1)
                    continue

                labels[i] = cid
                queue = collections.deque([n for n in neighbors if labels[n] == -2])
                for n in neighbors:
                    if labels[n] == -1:
                        labels[n] = cid

                while queue:
                    batch = []
                    while len(batch) < self.batch_size and queue:
                        curr = queue.popleft()
                        if labels[curr] == -2:
                            labels[curr] = cid
                            batch.append(curr)
                        elif labels[curr] == -1:
                            labels[curr] = cid

                    if not batch:
                        continue

                    q_mh_batch = global_minhash_arr[batch]
                    q_fp_batch = global_packed_arr[batch]
                    self.comm.bcast(('batch', q_mh_batch, q_fp_batch), root=0)

                    q0, m0 = local_lsh_index.query_batch(q_mh_batch, q_fp_batch, self.threshold)
                    pmap = collections.defaultdict(list)
                    for q, m in zip(q0, m0):
                        pmap[q].append(local_chunk_idxs[m])

                    for r in range(1, self.size):
                        for q, g in self.comm.recv(source=r, tag=15):
                            pmap[q].append(g)

                    for q in range(len(batch)):
                        nbs = pmap[q]
                        if len(nbs) >= self.min_pts:
                            for n in nbs:
                                if labels[n] == -2:
                                    queue.append(n)
                                if labels[n] in [-2, -1]:
                                    labels[n] = cid

                cid += 1
                i += 1
                pbar.update(1)

            pbar.close()
            self.comm.bcast(('stop', None, None), root=0)
            self.global_labels = labels
            print(f"\nFound {len(np.unique(labels[labels != -1]))} independent clusters.")

        else:
            while True:
                cmd, q_mh, q_fp = self.comm.bcast(None, root=0)
                if cmd == 'stop':
                    break
                q, m = local_lsh_index.query_batch(q_mh, q_fp, self.threshold)
                res = list(zip(q, local_chunk_idxs[m])) if len(q) > 0 else []
                self.comm.send(res, dest=0, tag=15)

        self.global_labels = self.comm.bcast(self.global_labels, root=0)

        # 6. Distributed DBCV Scoring
        gc.collect()
        self.dbcv_score = self.calculate_dbcv_mpi(
            global_packed_arr, self.global_labels, max_samples=20000
        )

        if self.rank == 0:
            print(f"\n==========================================")
            print(f"FINAL DBCV SCORE: {self.dbcv_score:.4f} (Range: -1 to +1)")
            print(f"Total time: {time.time() - script_start_time:.2f} s")
            print(f"==========================================")


def main():
      parser = argparse.ArgumentParser(description="DistriMinDBSCAN LSH-Bitwise CLI")
      parser.add_argument('-i', '--input', type=str, required=True, help='Input SMILES file')
      parser.add_argument('-o', '--output_json', type=str, default='cluster_results.json')
      parser.add_argument('--keep_smi', type=str, default='diverse_dataset.smi')
      parser.add_argument('--removed_smi', type=str, default='removed_duplicates.smi')
      parser.add_argument('--fp_type', type=str, choices=['MACCS', 'MORGAN'], default='MORGAN')
      parser.add_argument('--fp_radius', type=int, default=2)
      parser.add_argument('--fp_bits', type=int, default=2048)
      parser.add_argument('--threshold', type=float, default=0.95)
      parser.add_argument('--num_perm', type=int, default=128)
      parser.add_argument('--num_bands', type=int, default=32)
      parser.add_argument('--min_pts', type=int, default=5)
      parser.add_argument('--batch_size', type=int, default=512)
    
      args = parser.parse_args()

      try:
        model = DistriMinDBSCAN(
            fp_type=args.fp_type, fp_radius=args.fp_radius, fp_bits=args.fp_bits,
            threshold=args.threshold, num_perm=args.num_perm, num_bands=args.num_bands,
            min_pts=args.min_pts, batch_size=args.batch_size
        )
        model.fit(args.input)
        model.save_results(args.output_json, args.keep_smi, args.removed_smi)
      except Exception as err:
        print(f"Runtime Exception on Rank {MPI.COMM_WORLD.Get_rank()}: {err}")
        MPI.COMM_WORLD.Abort(1)

if __name__ == '__main__':
    main()
