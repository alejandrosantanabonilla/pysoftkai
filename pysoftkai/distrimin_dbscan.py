"""
DistriMinDBSCAN: Distributed MinHash DBSCAN Clustering for Chemical Libraries.
Utilizes MPI, LSH (MinHash), and Numba to achieve highly scalable topological clustering.
"""

import argparse
import collections
import gc
import json
import os
import sys
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
from datasketch import MinHash
from mpi4py import MPI
from numba import njit
from rdkit import Chem
from rdkit.Chem import AllChem, MACCSkeys
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)


@njit(fastmath=True, cache=True)
def _numba_batch_jaccard(query_batch, reference_chunk, threshold):
    """
    JIT-compiled, heavily optimized batch Jaccard similarity calculator.

    This function compares a batch of query MinHash signatures against a 
    reference chunk of signatures. It counts the exact matches across permutations
    and returns pairs that meet or exceed the specified similarity threshold.

    Parameters
    ----------
    query_batch : numpy.ndarray
        A 2D array of shape (num_queries, num_permutations) containing 
        the integer hash values of the queries.
    reference_chunk : numpy.ndarray
        A 2D array of shape (num_references, num_permutations) containing 
        the integer hash values of the reference database chunk.
    threshold : float
        The minimum Jaccard similarity required to register a match (e.g., 0.95).

    Returns
    -------
    tuple of numpy.ndarray
        A tuple containing two 1D integer arrays (query_idxs, match_idxs).
        The corresponding indices in these arrays represent a matched pair.
    """
    num_queries, num_refs = query_batch.shape[0], reference_chunk.shape[0]
    num_perm = query_batch.shape[1]
    
    # Pre-allocate arrays (assume max 500 matches per query to prevent memory explosion)
    max_matches = num_queries * 500
    query_idxs = np.empty(max_matches, dtype=np.int32)
    match_idxs = np.empty(max_matches, dtype=np.int32)
    
    count = 0
    for i in range(num_queries):
        q_hash = query_batch[i]
        for j in range(num_refs):
            matches = 0
            for k in range(num_perm):
                if q_hash[k] == reference_chunk[j][k]:
                    matches += 1
            
            if matches / num_perm >= threshold:
                if count < max_matches:
                    query_idxs[count] = i
                    match_idxs[count] = j
                    count += 1
                else:
                    return query_idxs[:count], match_idxs[:count]
                    
    return query_idxs[:count], match_idxs[:count]


class DistriMinDBSCAN:
    """
    A class for distributed clustering of chemical libraries using MinHash and DBSCAN.
    
    This class leverages MPI for parallel execution, mapping SMILES strings 
    to high-dimensional topological representations, applying LSH dimensionality
    reduction, and performing a custom distributed density-based clustering algorithm.
    
    Attributes
    ----------
    fp_type : str
        The type of fingerprint to generate ('MACCS' or 'MORGAN').
    fp_radius : int
        The radius for Morgan fingerprints (ignored if fp_type='MACCS').
    fp_bits : int
        The bit length for Morgan fingerprints (ignored if fp_type='MACCS').
    threshold : float
        The minimum Jaccard similarity required to consider two molecules as neighbors.
    num_perm : int
        The number of permutations (signature length) for the MinHash algorithm.
    min_pts : int
        The minimum number of neighbors required to form a dense cluster (DBSCAN core point).
    batch_size : int
        The number of queries processed simultaneously during the vectorized DBSCAN.
    comm : MPI.Comm
        The MPI communicator used for distributed operations.
    rank : int
        The process ID within the MPI communicator.
    size : int
        The total number of processes in the MPI communicator.
    global_labels : numpy.ndarray or None
        An array holding the final cluster ID for each molecule. Noise is denoted by -1.
    smiles_list : list of str or None
        The deduplicated list of valid SMILES strings parsed from the input.
    ch_score : float or None
        The computed Calinski-Harabasz score of the resulting clusters.
    """
    
    def __init__(self, fp_type='MACCS', fp_radius=3, fp_bits=2048, 
                 threshold=0.95, num_perm=2048, min_pts=5, batch_size=512):
        """
        Initializes the DistriMinDBSCAN clustering object.

        Parameters
        ----------
        fp_type : str, optional
            The fingerprinting algorithm to use. Default is 'MACCS'.
        fp_radius : int, optional
            The radius of Morgan fingerprints. Default is 3.
        fp_bits : int, optional
            The number of bits for Morgan fingerprints. Default is 2048.
        threshold : float, optional
            The similarity threshold for density reachability. Default is 0.95.
        num_perm : int, optional
            The length of the MinHash signature. Default is 2048.
        min_pts : int, optional
            The minimum neighborhood size for DBSCAN core points. Default is 5.
        batch_size : int, optional
            The number of queries to vectorize simultaneously. Default is 512.
        """
        self.fp_type = fp_type.upper()
        self.fp_radius = fp_radius
        self.fp_bits = fp_bits
        self.threshold = threshold
        self.num_perm = num_perm
        self.min_pts = min_pts
        self.batch_size = batch_size
        
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.size = self.comm.Get_size()
        
        self.global_labels = None
        self.smiles_list = None
        self.ch_score = None

    def _smiles_to_fp(self, smiles):
        """
        Converts a SMILES string to a binary RDKit fingerprint.

        Parameters
        ----------
        smiles : str
            The SMILES string of the molecule.

        Returns
        -------
        rdkit.DataStructs.cDataStructs.ExplicitBitVect or None
            The generated RDKit fingerprint object. Returns None if parsing fails.
            
        Raises
        ------
        ValueError
            If an unsupported `fp_type` was specified during class initialization.
        """
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None: return None
                
            if self.fp_type == 'MACCS':
                return MACCSkeys.GenMACCSKeys(mol)
            elif self.fp_type == 'MORGAN':
                return AllChem.GetMorganGenerator(radius=self.fp_radius, fpSize=self.fp_bits).GetFingerprint(mol)
            else:
                raise ValueError(f"Unsupported fingerprint type: {self.fp_type}")
        except Exception:
            return None

    def _fp_to_shingle_set(self, fp):
        """
        Extracts the indices of the 'ON' bits from a fingerprint to form a set.

        Parameters
        ----------
        fp : rdkit.DataStructs.cDataStructs.ExplicitBitVect
            The RDKit fingerprint.

        Returns
        -------
        set
            A Python set containing the integer indices of the active bits.
        """
        if fp is None: return set()
        return set(fp.GetOnBits())

    def _generate_minhash_signature_batch(self, fingerprint_sets_batch):
        """
        Generates MinHash signatures for a batch of fingerprint active-bit sets.

        Parameters
        ----------
        fingerprint_sets_batch : list of set
            A list containing the active bit sets for a batch of molecules.

        Returns
        -------
        list of datasketch.minhash.MinHash
            A list containing the populated MinHash objects for each molecule.
        """
        signatures = []
        iterator = tqdm(
            fingerprint_sets_batch, 
            total=len(fingerprint_sets_batch),
            desc='Generating MinHash Signatures', 
            disable=(self.rank != 0), 
            ncols=100
        )
        
        for fingerprint_set in iterator:
            m = MinHash(num_perm=self.num_perm)
            if fingerprint_set:
                encoded_set = [str(bit).encode('utf8') for bit in fingerprint_set]
                m.update_batch(encoded_set)
            signatures.append(m)
        return signatures

    def calculate_ch_robust(self, global_hash_array, global_assignment_array, local_hash_array, local_valid_indices):
        """
        Calculates the Calinski-Harabasz score using distributed map-reduce.
        
        This method avoids broadcasting massive centroid dictionaries by utilizing
        a variance decomposition strategy (SS_Within = SS_Total - SS_Between), 
        calculating global variance properties cooperatively across MPI nodes.

        Parameters
        ----------
        global_hash_array : numpy.ndarray
            The full 2D array of all MinHash signatures across the dataset.
        global_assignment_array : numpy.ndarray
            The 1D array containing the cluster labels assigned to each molecule.
        local_hash_array : numpy.ndarray
            The chunk of MinHash signatures specifically held in memory by the local MPI rank.
        local_valid_indices : numpy.ndarray
            The global indices corresponding to the local_hash_array data.

        Returns
        -------
        float
            The final calculated Calinski-Harabasz score indicating cluster quality.
        """
        if self.rank == 0:
            print("\n[ANALYSIS] Calculating CH Score (Robust Decomposition Method)...")
        
        local_labels = np.array([global_assignment_array[i] for i in local_valid_indices])
        local_mask = (local_labels != -1)
        local_hashes_clean = local_hash_array[local_mask].astype(np.float64)
        local_count = len(local_hashes_clean)

        # Global Mean (Map-Reduce)
        local_sum = np.sum(local_hashes_clean, axis=0) if local_count > 0 else np.zeros(self.num_perm)
        global_sum = np.zeros(self.num_perm)
        self.comm.Allreduce(local_sum, global_sum, op=MPI.SUM)
        
        total_non_noise = self.comm.allreduce(local_count, op=MPI.SUM)
        if total_non_noise == 0: return 0.0
        
        global_mean = global_sum / total_non_noise
        
        # SS_Total (Map-Reduce)
        local_ss_total = 0.0
        if local_count > 0:
            diff = local_hashes_clean - global_mean
            local_ss_total = np.sum(diff**2)
        global_ss_total = self.comm.allreduce(local_ss_total, op=MPI.SUM)

        # SS_Between (Rank 0 Only)
        ss_between = 0.0
        num_clusters = 0
        
        if self.rank == 0:
            non_noise_indices = np.where(global_assignment_array != -1)[0]
            labels_clean = global_assignment_array[non_noise_indices]
            hashes_clean = global_hash_array[non_noise_indices].astype(np.float64)
            
            unique_labels = np.unique(labels_clean)
            num_clusters = len(unique_labels)
            
            if num_clusters >= 2:
                for label in tqdm(unique_labels, desc="Computing Centroids"):
                    cluster_mask = (labels_clean == label)
                    cluster_points = hashes_clean[cluster_mask]
                    centroid = np.mean(cluster_points, axis=0)
                    diff_c = centroid - global_mean
                    ss_between += len(cluster_points) * np.sum(diff_c**2)

        num_clusters = self.comm.bcast(num_clusters, root=0)
        ss_between = self.comm.bcast(ss_between, root=0)

        if num_clusters < 2: return 0.0

        # SS_Within derivation
        ss_within = max(0.0, global_ss_total - ss_between)
        if ss_within == 0: return 0.0

        denom_ssb = (num_clusters - 1)
        denom_ssw = (total_non_noise - num_clusters)
        
        if denom_ssb <= 0 or denom_ssw <= 0: return 0.0
        return (ss_between / denom_ssb) / (ss_within / denom_ssw)

    def save_results(self, output_json='cluster_results.json', keep_smi='diverse_dataset.smi', 
                     removed_smi='removed_duplicates.smi', plot_image='cluster_histogram.png'):
        """
        Saves the resulting clusters to disk and generates analytical plots.
        
        This method is only executed by the master node (Rank 0). It exports the full
        cluster mapping, splits the dataset into diverse and redundant components, 
        and visualizes the largest structural families.

        Parameters
        ----------
        output_json : str, optional
            The file path to save the JSON mapping of Cluster IDs to SMILES.
        keep_smi : str, optional
            The file path to output the maximally diverse database (one representative per cluster).
        removed_smi : str, optional
            The file path to output the identified redundant analogues.
        plot_image : str, optional
            The file path to save the histogram plot of the largest clusters.
            
        Returns
        -------
        None
        """
        if self.rank != 0 or self.global_labels is None:
            return

        # 1. Save JSON
        print(f"\n[SAVE] Saving cluster results to {output_json}...")
        unique_labels = np.unique(self.global_labels[self.global_labels != -1])
        clusters_dict = {}
        for label in unique_labels:
            indices = np.where(self.global_labels == label)[0]
            valid_smiles = [self.smiles_list[i] for i in indices if i < len(self.smiles_list)]
            clusters_dict[f'cluster_{label}'] = valid_smiles
        with open(output_json, 'w') as f:
            json.dump(clusters_dict, f, indent=4)
            
        # 2. Save SMILES
        print("\n[SAVE] Generating maximal diverse database...")
        seen_clusters = set()
        count_noise, count_reps, count_removed = 0, 0, 0
        
        with open(keep_smi, 'w') as f_keep, open(removed_smi, 'w') as f_remove:
            for i, label in enumerate(self.global_labels):
                if i >= len(self.smiles_list): break
                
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

        # 3. Plot
        if not clusters_dict: return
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
        Executes the complete distributed clustering pipeline.
        
        Reads the input SMILES file, handles distributed fingerprint generation,
        computes MinHash signatures locally, gathers the global signature matrix,
        and executes the custom vectorized DBSCAN algorithm across the MPI network.
        It concludes by automatically invoking the Calinski-Harabasz validation.

        Parameters
        ----------
        input_file : str
            The path to the text file containing the input library (one SMILES per line).

        Returns
        -------
        None
            The method sets `self.global_labels` and `self.ch_score` internally upon completion.
        """
        script_start_time = time.time()

        # 1. Loading
        if self.rank == 0:
            try:
                with open(input_file, "r") as f:
                    self.smiles_list = list(set(l.strip() for l in f if l.strip()))
            except FileNotFoundError:
                print(f"Error: Input file {input_file} not found.")
                self.comm.Abort(1)
        self.smiles_list = self.comm.bcast(self.smiles_list, root=0)

        # 2. Fingerprinting
        local_indices = np.array_split(np.arange(len(self.smiles_list)), self.size)[self.rank]
        valid_local = [(i, self._smiles_to_fp(self.smiles_list[i])) for i in local_indices]
        gathered = self.comm.gather([v for v in valid_local if v[1] is not None], root=0)

        num_mols = 0
        if self.rank == 0:
            flat = sorted([x for sub in gathered for x in sub], key=lambda x: x[0])
            self.smiles_list = [self.smiles_list[x[0]] for x in flat]
            all_fps = [x[1] for x in flat]
            num_mols = len(all_fps)
            if num_mols == 0:
                print("No valid molecules parsed. Exiting.")
                self.comm.Abort(1)
        else:
            all_fps = None

        num_mols = self.comm.bcast(num_mols, root=0)
        all_fps = self.comm.bcast(all_fps, root=0)
        self.smiles_list = self.comm.bcast(self.smiles_list, root=0)

        # 3. MinHash
        local_chunk_idxs = np.array_split(np.arange(num_mols), self.size)[self.rank]
        local_fp_chunk = [all_fps[i] for i in local_chunk_idxs]
        local_sigs = self._generate_minhash_signature_batch([self._fp_to_shingle_set(fp) for fp in local_fp_chunk])
        local_hash_arr = np.array([s.hashvalues for s in local_sigs], dtype=np.uint64)

        # 4. Manual Gather
        global_hash_arr = None
        if self.rank == 0:
            global_hash_arr = np.empty((num_mols, self.num_perm), dtype=np.uint64)
            if len(local_chunk_idxs) > 0: 
                global_hash_arr[local_chunk_idxs] = local_hash_arr
                
            for r in range(1, self.size):
                try:
                    idxs, data = self.comm.recv(source=r, tag=r)
                    if len(idxs) > 0: 
                        global_hash_arr[idxs] = data
                except Exception as e:
                    print(f"MPI Transfer Error on rank 0 from rank {r}: {e}")
                    self.comm.Abort(1)
        else:
            self.comm.send((local_chunk_idxs, local_hash_arr), dest=0, tag=self.rank)

        # 5. Vectorized DBSCAN
        local_ref = local_hash_arr
        
        if self.rank == 0:
            print(f"\n[CLUSTERING] Vectorized DBSCAN (MinPts={self.min_pts}, Batch={self.batch_size})...")
            labels = np.full(num_mols, -2, dtype=np.int32)
            cid = 0
            pbar = tqdm(total=num_mols, desc="Clustering Progress")
            i = 0
            
            while i < num_mols:
                if labels[i] != -2:
                    i += 1
                    pbar.update(1)
                    continue

                self.comm.bcast(('single', global_hash_arr[i:i+1]), root=0)
                q0, m0 = _numba_batch_jaccard(global_hash_arr[i:i+1], local_ref, self.threshold)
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
                    if labels[n] == -1: labels[n] = cid
                
                while queue:
                    batch = []
                    while len(batch) < self.batch_size and queue:
                        curr = queue.popleft()
                        if labels[curr] == -2:
                            labels[curr] = cid
                            batch.append(curr)
                        elif labels[curr] == -1: 
                            labels[curr] = cid
                    
                    if not batch: continue
                    self.comm.bcast(('batch', global_hash_arr[batch]), root=0)
                    
                    q0, m0 = _numba_batch_jaccard(global_hash_arr[batch], local_ref, self.threshold)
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
                                if labels[n] == -2: queue.append(n)
                                if labels[n] in [-2, -1]: labels[n] = cid
                    
                cid += 1
                i += 1
                pbar.update(1)
                
            pbar.close()
            self.comm.bcast(('stop', None), root=0)
            self.global_labels = labels
            print(f"\nFound {len(np.unique(labels[labels!=-1]))} independent clusters.")
            
        else:
            while True:
                cmd, dat = self.comm.bcast(None, root=0)
                if cmd == 'stop': break
                q, m = _numba_batch_jaccard(dat, local_ref, self.threshold)
                res = list(zip(q, local_chunk_idxs[m])) if len(q) > 0 else []
                self.comm.send(res, dest=0, tag=15)

        self.global_labels = self.comm.bcast(self.global_labels, root=0)

        # 6. Scoring
        gc.collect() 
        self.ch_score = self.calculate_ch_robust(global_hash_arr, self.global_labels, local_hash_arr, local_chunk_idxs)
        
        if self.rank == 0:
            print(f"\n==========================================")
            print(f"FINAL CH SCORE: {self.ch_score:.4f}")
            print(f"Total time: {time.time() - script_start_time:.2f} s")
            print(f"==========================================")


# =========================================================================
# CLI Interface
# =========================================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="DistriMinDBSCAN CLI")
    parser.add_argument('-i', '--input', type=str, required=True, help='Input SMILES file')
    parser.add_argument('-o', '--output_json', type=str, default='cluster_results.json')
    parser.add_argument('--keep_smi', type=str, default='diverse_dataset.smi')
    parser.add_argument('--removed_smi', type=str, default='removed_duplicates.smi')
    parser.add_argument('--fp_type', type=str, choices=['MACCS', 'MORGAN'], default='MACCS')
    parser.add_argument('--fp_radius', type=int, default=3)
    parser.add_argument('--fp_bits', type=int, default=2048)
    parser.add_argument('--threshold', type=float, default=0.95)
    parser.add_argument('--num_perm', type=int, default=2048)
    parser.add_argument('--min_pts', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=512)
    
    args = parser.parse_args()

    try:
        model = DistriMinDBSCAN(
            fp_type=args.fp_type, fp_radius=args.fp_radius, fp_bits=args.fp_bits,
            threshold=args.threshold, num_perm=args.num_perm, 
            min_pts=args.min_pts, batch_size=args.batch_size
        )
        model.fit(args.input)
        model.save_results(args.output_json, args.keep_smi, args.removed_smi)
    except Exception as err:
        print(f"Runtime Exception on Rank {MPI.COMM_WORLD.Get_rank()}: {err}")
        MPI.COMM_WORLD.Abort(1)
