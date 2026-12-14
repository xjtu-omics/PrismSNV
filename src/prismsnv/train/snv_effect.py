import argparse
import datetime
import os
import warnings
from typing import Iterable, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import yaml
from anndata import AnnData, read_h5ad
from numba.core.errors import NumbaPendingDeprecationWarning
from scipy import sparse
from sklearn.cluster import KMeans
from torch.nn.parallel import DistributedDataParallel

warnings.filterwarnings(
    "ignore",
    category=NumbaPendingDeprecationWarning,
)

try:
    from .checkpoint import (
        load_snv_checkpoint,
        make_checkpoint_metadata,
        save_snv_checkpoint,
        validate_checkpoint_metadata,
    )
    from .utility import (
        DEFAULT_PAIR_CHUNK,
        RESOLUTION,
        _align_celltypes_for_scores,
        _distributed_env_ready,
        _encode_latent_representation,
        _filter_snv_to_standard_chromosomes,
        _normalise_score_column_minmax,
        _prepare_annotation_dataframe,
        _prepare_celltype_score_lookup,
        _read_annotation_table,
        _strip_distributed_prefix,
        align_adata_rna_with_genes,
        batch_score_snvs_by_cell,
        chunk_iter,
        cluster_cells,
        compute_cell_perturbation_scores,
        filter_highly_cooccurring_snvs_by_celltype,
        filter_snv_by_counts,
        get_device,
        log,
        log_model_parameter_summary,
        plot_cell_perturbation_umap,
        resolve_eval_only_checkpoint,
        score_by_celltype,
        set_seed,
        tensors_from_anndata,
    )
except ImportError:
    from checkpoint import (
        load_snv_checkpoint,
        make_checkpoint_metadata,
        save_snv_checkpoint,
        validate_checkpoint_metadata,
    )
    from utility import (
        DEFAULT_PAIR_CHUNK,
        RESOLUTION,
        _align_celltypes_for_scores,
        _distributed_env_ready,
        _encode_latent_representation,
        _filter_snv_to_standard_chromosomes,
        _normalise_score_column_minmax,
        _prepare_annotation_dataframe,
        _prepare_celltype_score_lookup,
        _read_annotation_table,
        _strip_distributed_prefix,
        align_adata_rna_with_genes,
        batch_score_snvs_by_cell,
        chunk_iter,
        cluster_cells,
        compute_cell_perturbation_scores,
        filter_highly_cooccurring_snvs_by_celltype,
        filter_snv_by_counts,
        get_device,
        log,
        log_model_parameter_summary,
        plot_cell_perturbation_umap,
        resolve_eval_only_checkpoint,
        score_by_celltype,
        set_seed,
        tensors_from_anndata,
    )

try:  # pragma: no cover - import resolution differs for package/script usage
    from .pre_train import safe_load_backbone_into_snv_model
except ImportError:  # pragma: no cover - fallback when executed as a script
    from pre_train import safe_load_backbone_into_snv_model  # type: ignore


SCORE_COLUMN = "score_euclidean"
COSINE_DISTANCE_SCORE_COLUMN = "score_cosine_distance"

DEFAULT_SNV_EMB_DIM = 16
DEFAULT_SNV_L2_LAMBDA = 1.0
DEFAULT_N_BASAL_CLUSTERS = 5
MIN_BASAL_GROUP_CELLS = 20
DEFAULT_VAL_FRACTION = 0.1
DEFAULT_EARLY_STOP_PATIENCE = 25


def _save_snv_name_array(path: str, snv_names: Iterable[str], label: str) -> None:
    """Save the SNV order used by a checkpoint as a plain NumPy string array."""
    parent_dir = os.path.dirname(path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    snv_array = np.asarray([str(name) for name in snv_names], dtype=str)
    np.save(path, snv_array)
    log(f"[INFO] Saved {label} ({snv_array.size} SNVs) to: {path}")


def _setup_distributed_training(
    device: Optional[torch.device] = None,
) -> Tuple[bool, int, int, torch.device]:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for snv_effect.py. Please run this workflow in a CUDA-enabled environment."
        )

    rank = 0
    world_size = 1
    use_distributed = False

    env_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    can_initialise = (
        dist.is_available()
        and torch.cuda.is_available()
        and _distributed_env_ready()
        and env_world_size > 1
    )

    if can_initialise and not dist.is_initialized():
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            timeout=datetime.timedelta(hours=5),
        )

    if dist.is_initialized():
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count()))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        use_distributed = True
    if device is None:
        device = get_device("cuda")

    return use_distributed, rank, world_size, device


def _load_backbone_batch_embedding(
    model: nn.Module,
    backbone_ckpt: str,
    device: Optional[Union[str, torch.device]] = "cuda",
) -> None:
    """Calibrate frozen decoder batch embeddings from the pretrained backbone."""
    map_location = device if device is not None else "cpu"
    ckpt_sd = torch.load(backbone_ckpt, map_location=map_location)
    weight = ckpt_sd.get("batch_emb.weight") if isinstance(ckpt_sd, dict) else None
    if not isinstance(weight, torch.Tensor):
        return
    target = model.batch_emb.weight
    if weight.shape == target.shape:
        with torch.no_grad():
            target.copy_(weight.to(device=target.device, dtype=target.dtype))
        log("[Transfer] Copied batch_emb.weight with matching batch count.")
    elif weight.ndim == 2 and weight.shape[1] == target.shape[1]:
        with torch.no_grad():
            mean_vec = weight.mean(dim=0, keepdim=True).to(
                device=target.device, dtype=target.dtype
            )
            target.copy_(mean_vec.expand_as(target))
        log(
            "[Transfer] Initialized batch_emb.weight from pretrained mean vector "
            "(pretrained batches=%d, target batches=%d).",
            weight.shape[0],
            target.shape[0],
        )


def _freeze_rna_backbone(model: nn.Module) -> list[nn.Parameter]:
    """Freeze RNA encoder/decoder parameters and train only the SNV latent-shift branch."""
    trainable_prefixes = ("snv_embedding.", "snv_proj.")
    trainables = []
    for name, parameter in model.named_parameters():
        is_snv_param = name.startswith(trainable_prefixes)
        parameter.requires_grad = is_snv_param
        if is_snv_param:
            trainables.append(parameter)
    return trainables


def _to_csr_matrix(matrix: Union[torch.Tensor, np.ndarray, sparse.spmatrix]) -> sparse.csr_matrix:
    """Convert dense or sparse SNV matrices to a float32 CSR matrix."""
    if sparse.issparse(matrix):
        csr = matrix.tocsr().astype(np.float32)
    elif isinstance(matrix, torch.Tensor):
        csr = sparse.csr_matrix(matrix.detach().cpu().numpy().astype(np.float32))
    else:
        csr = sparse.csr_matrix(np.asarray(matrix, dtype=np.float32))
    csr.eliminate_zeros()
    return csr


def _row_log_umi(
    rna_matrix: Union[torch.Tensor, np.ndarray, sparse.spmatrix],
) -> np.ndarray:
    """Compute per-cell ``log1p(total UMI)`` without densifying sparse RNA matrices."""
    if sparse.issparse(rna_matrix):
        totals = np.asarray(rna_matrix.sum(axis=1)).ravel().astype(np.float64)
    elif isinstance(rna_matrix, torch.Tensor):
        totals = rna_matrix.detach().sum(dim=1).cpu().numpy().astype(np.float64)
    else:
        totals = np.asarray(rna_matrix, dtype=np.float64).sum(axis=1).ravel()
    return np.log1p(np.maximum(totals, 0.0))


def _assign_coarse_basal_clusters(
    z_obs: np.ndarray,
    log_umi: np.ndarray,
    train_indices: np.ndarray,
    n_basal_clusters: int,
    seed: int,
    device: torch.device,
    use_distributed: bool = False,
    rank: int = 0,
) -> Tuple[np.ndarray, int]:
    """Partition cells into coarse macro-lineages via UMI-residualized KMeans fitted on training cells."""
    n_cells = z_obs.shape[0]
    k_eff = min(int(n_basal_clusters), max(1, len(train_indices) // 2))
    if k_eff <= 1:
        return np.zeros(n_cells, dtype=np.int64), 1

    if (not use_distributed) or rank == 0:
        u_tr = log_umi[train_indices]
        z_tr = z_obs[train_indices].astype(np.float64)
        u_mean = float(u_tr.mean())
        z_mean = z_tr.mean(axis=0, keepdims=True)
        u_tr_c = u_tr - u_mean
        z_tr_c = z_tr - z_mean
        denom = float(u_tr_c @ u_tr_c)
        if denom > 1e-12:
            beta = (u_tr_c @ z_tr_c) / denom
            z_tr_res = (z_tr_c - np.outer(u_tr_c, beta)).astype(np.float32)
            z_all_res = (
                (z_obs.astype(np.float64) - z_mean)
                - np.outer(log_umi - u_mean, beta)
            ).astype(np.float32)
        else:
            z_tr_res = z_tr_c.astype(np.float32)
            z_all_res = (z_obs.astype(np.float64) - z_mean).astype(np.float32)

        km = KMeans(n_clusters=k_eff, n_init=20, random_state=seed)
        km.fit(z_tr_res)
        lineage_ids = km.predict(z_all_res).astype(np.int64)
    else:
        lineage_ids = np.zeros(n_cells, dtype=np.int64)

    if use_distributed:
        lineage_tensor = torch.from_numpy(lineage_ids).to(device=device, dtype=torch.int64)
        dist.broadcast(lineage_tensor, src=0)
        lineage_ids = lineage_tensor.cpu().numpy().astype(np.int64)

    return lineage_ids, k_eff


def _estimate_group_alt_fractions(
    g_csr: sparse.csr_matrix,
    group_array: np.ndarray,
    train_indices: np.ndarray,
    p_batch: np.ndarray,
    k_clusters: int,
) -> np.ndarray:
    """Estimate per-(batch, coarse cluster, SNV) alt fractions on training cells with batch fallback."""
    if k_clusters <= 1:
        return p_batch
    g_train = g_csr[train_indices]
    grp_train = group_array[train_indices]
    n_batches, n_snvs = p_batch.shape
    n_groups = n_batches * k_clusters
    p_group = np.empty((n_groups, n_snvs), dtype=np.float32)
    for gid in range(n_groups):
        p_group[gid] = p_batch[gid // k_clusters]
        mask = grp_train == gid
        if not np.any(mask):
            continue
        sub = g_train[mask]
        pos = np.asarray((sub == 1).sum(axis=0)).ravel().astype(np.float64)
        neg = np.asarray((sub == -1).sum(axis=0)).ravel().astype(np.float64)
        tot = pos + neg
        has_obs = tot > 0
        p_group[gid, has_obs] = (pos[has_obs] / tot[has_obs]).astype(np.float32)
    return p_group


def _compute_umi_residualized_basal_target(
    z_obs: np.ndarray,
    log_umi: np.ndarray,
    group_array: np.ndarray,
    train_indices: np.ndarray,
    n_groups: int,
    k_clusters: int,
    batch_means: np.ndarray,
) -> np.ndarray:
    """Compute per-(batch, coarse cluster) basal targets orthogonal to ``log_umi``.

    Fits ``z_obs ~ intercept + beta * log_umi`` strictly on training cells within each
    basal group (falling back to the per-batch mean, log-UMI mean, and UMI slope for
    small groups) so library-size variance embedded in the RNA latent cannot leak into
    SNV shifts.
    """
    z_target = np.empty_like(z_obs, dtype=np.float32)
    z_tr_all = z_obs[train_indices].astype(np.float64)
    u_tr_all = log_umi[train_indices].astype(np.float64)
    u_global_mean = float(u_tr_all.mean())
    z_global_mean = z_tr_all.mean(axis=0)
    uc_global = u_tr_all - u_global_mean
    denom_global = float(uc_global @ uc_global)
    beta_global = (
        (uc_global @ (z_tr_all - z_global_mean)) / denom_global
        if denom_global > 1e-12
        else np.zeros(z_obs.shape[1], dtype=np.float64)
    )

    n_batches = batch_means.shape[0]
    batch_u_means = np.full(n_batches, u_global_mean, dtype=np.float64)
    batch_betas = np.tile(beta_global[None, :], (n_batches, 1))
    batch_train = group_array[train_indices] // k_clusters
    for batch_id in range(n_batches):
        tr_b = train_indices[batch_train == batch_id]
        if tr_b.size == 0:
            continue
        u_b = log_umi[tr_b].astype(np.float64)
        u_bm = float(u_b.mean())
        batch_u_means[batch_id] = u_bm
        if tr_b.size >= MIN_BASAL_GROUP_CELLS:
            uc_b = u_b - u_bm
            denom_b = float(uc_b @ uc_b)
            if denom_b > 1e-12:
                z_b = z_obs[tr_b].astype(np.float64)
                batch_betas[batch_id] = (
                    uc_b @ (z_b - batch_means[batch_id].astype(np.float64))
                ) / denom_b

    for gid in range(n_groups):
        all_g = np.flatnonzero(group_array == gid)
        if all_g.size == 0:
            continue
        batch_id = gid // k_clusters
        tr_g = train_indices[group_array[train_indices] == gid]
        if tr_g.size >= MIN_BASAL_GROUP_CELLS:
            u_g = log_umi[tr_g].astype(np.float64)
            z_g = z_obs[tr_g].astype(np.float64)
            u_mean = float(u_g.mean())
            z_mean = z_g.mean(axis=0)
            uc = u_g - u_mean
            denom = float(uc @ uc)
            beta = (uc @ (z_g - z_mean)) / denom if denom > 1e-12 else batch_betas[batch_id]
            z_target[all_g] = (
                (z_obs[all_g].astype(np.float64) - z_mean)
                - np.outer(log_umi[all_g] - u_mean, beta)
            ).astype(np.float32)
        else:
            batch_mean = batch_means[batch_id].astype(np.float64)
            z_target[all_g] = (
                (z_obs[all_g].astype(np.float64) - batch_mean)
                - np.outer(log_umi[all_g] - batch_u_means[batch_id], batch_betas[batch_id])
            ).astype(np.float32)

    return z_target


def _estimate_batch_alt_fractions(
    g_csr: sparse.csr_matrix,
    batch_array: np.ndarray,
    train_indices: np.ndarray,
    n_batches: int,
) -> np.ndarray:
    """Estimate per-(batch, SNV) alt-allele fractions strictly on training cells."""
    g_train = g_csr[train_indices]
    b_train = batch_array[train_indices]
    n_snvs = g_train.shape[1]

    pos_global = np.asarray((g_train == 1).sum(axis=0)).ravel().astype(np.float64)
    neg_global = np.asarray((g_train == -1).sum(axis=0)).ravel().astype(np.float64)
    tot_global = pos_global + neg_global
    p_global = np.divide(
        pos_global,
        tot_global,
        out=np.full(n_snvs, 0.5, dtype=np.float64),
        where=tot_global > 0,
    )

    p_mat = np.tile(p_global[None, :], (n_batches, 1))
    for batch_id in range(n_batches):
        mask = b_train == batch_id
        if not np.any(mask):
            continue
        sub = g_train[mask]
        pos = np.asarray((sub == 1).sum(axis=0)).ravel().astype(np.float64)
        neg = np.asarray((sub == -1).sum(axis=0)).ravel().astype(np.float64)
        tot = pos + neg
        has_obs = tot > 0
        p_mat[batch_id, has_obs] = pos[has_obs] / tot[has_obs]
    return p_mat.astype(np.float32)


def _build_centered_snv_csr(
    g_csr: sparse.csr_matrix,
    batch_array: np.ndarray,
    p_mat: np.ndarray,
) -> sparse.csr_matrix:
    """Transform {-1, 0, +1} genotypes into per-batch covered-centered coefficients.

    For each observed entry in batch ``b`` and locus ``j`` with alt fraction ``p``:
    ``+1 -> +2 * (1 - p)`` and ``-1 -> -2 * p``. This keeps the counterfactual flip
    step identically ``2.0`` while ensuring zero mean across covered cells in each batch.
    """
    rows = np.repeat(np.arange(g_csr.shape[0], dtype=np.int64), np.diff(g_csr.indptr))
    cols = g_csr.indices
    vals = g_csr.data
    p = p_mat[batch_array[rows], cols]
    centered = np.where(vals > 0, 2.0 * (1.0 - p), -2.0 * p).astype(np.float32)
    return sparse.csr_matrix(
        (centered, g_csr.indices.copy(), g_csr.indptr.copy()),
        shape=g_csr.shape,
        dtype=np.float32,
    )


def _stratified_train_val_split(
    batch_array: np.ndarray,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a deterministic batch-stratified train/validation cell split."""
    n_cells = len(batch_array)
    rng = np.random.default_rng(seed)
    train_parts = []
    val_parts = []

    for batch_id in sorted(np.unique(batch_array).tolist()):
        rows = np.flatnonzero(batch_array == batch_id).copy()
        rng.shuffle(rows)
        n_val = max(1, int(round(val_fraction * len(rows)))) if len(rows) >= 5 else 0
        val_parts.append(rows[:n_val])
        train_parts.append(rows[n_val:])

    train_idx = np.sort(np.concatenate(train_parts)) if train_parts else np.arange(n_cells)
    val_idx = np.sort(np.concatenate(val_parts)) if val_parts else np.empty(0, dtype=np.int64)
    if val_idx.size == 0 and n_cells >= 10:
        perm = rng.permutation(n_cells)
        n_val = max(1, int(round(val_fraction * n_cells)))
        val_idx = np.sort(perm[:n_val])
        train_idx = np.sort(perm[n_val:])
    return train_idx, val_idx


@torch.no_grad()
def mean_latent_contribution_per_snv(
    model: nn.Module,
    rna_matrix: Union[torch.Tensor, np.ndarray, sparse.spmatrix],
    snv_matrix: Union[torch.Tensor, np.ndarray, sparse.spmatrix],
    batch_size: int = 256,
    pair_chunk: int = DEFAULT_PAIR_CHUNK,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Compute exact latent flip magnitude ``2 * ||W e_j||_2`` for observed SNVs."""
    del rna_matrix, batch_size, pair_chunk
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    projected = model.snv_proj(model.snv_embedding.weight.to(device))
    flip_norms = (2.0 * torch.linalg.vector_norm(projected, ord=2, dim=1)).cpu().numpy()

    if sparse.issparse(snv_matrix):
        observed = np.asarray((snv_matrix != 0).sum(axis=0)).ravel() > 0
    elif isinstance(snv_matrix, torch.Tensor):
        observed = (snv_matrix != 0).any(dim=0).cpu().numpy()
    else:
        observed = np.asarray(snv_matrix != 0).any(axis=0).ravel()

    return np.where(observed, flip_norms, 0.0).astype(np.float32, copy=False)


def rank_snvs_by_latent_contribution(
    model: nn.Module,
    rna_matrix: Union[torch.Tensor, np.ndarray, sparse.spmatrix],
    snv_matrix: Union[torch.Tensor, np.ndarray, sparse.spmatrix],
    adata_snv: AnnData,
    top_k: int = 2000,
    batch_size: int = 256,
    pair_chunk: int = DEFAULT_PAIR_CHUNK,
    device: Optional[torch.device] = None,
) -> pd.DataFrame:
    """Rank SNVs by their latent flip contribution."""
    scores = mean_latent_contribution_per_snv(
        model,
        rna_matrix,
        snv_matrix,
        batch_size=batch_size,
        pair_chunk=pair_chunk,
        device=device,
    )
    order = np.argsort(scores)[::-1]
    top_idx = order[:top_k]
    return pd.DataFrame(
        {
            "SNV": np.asarray(adata_snv.var_names)[top_idx],
            "Latent_Contribution_Score": scores[top_idx],
        }
    )


class SNVPerturbationModel(nn.Module):
    """Basal-latent decoupled SNV perturbation model with per-batch covered-centered alleles."""

    def __init__(
        self,
        n_genes: int,
        n_snvs: int,
        latent_dim: int = 128,
        snv_emb_dim: int = DEFAULT_SNV_EMB_DIM,
        n_batches: int = 1,
        batch_emb_dim: int = 16,
    ):
        super().__init__()
        self.n_genes = n_genes
        self.n_snvs = n_snvs
        self.latent_dim = latent_dim
        self.snv_emb_dim = snv_emb_dim
        self.n_batches = max(1, int(n_batches))
        self.batch_emb_dim = int(batch_emb_dim)

        # Frozen pretrained RNA encoder q(z|x)
        self.encoder = nn.Sequential(
            nn.Linear(n_genes, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
        )
        self.encoder_mu = nn.Linear(256, latent_dim)
        self.encoder_log_var = nn.Linear(256, latent_dim)

        # Low-rank SNV embedding and bias-free latent projection
        self.snv_embedding = nn.Embedding(n_snvs, snv_emb_dim)
        nn.init.normal_(self.snv_embedding.weight, mean=0.0, std=0.01)
        self.snv_proj = nn.Linear(snv_emb_dim, latent_dim, bias=False)

        # Frozen pretrained RNA decoder p(x|z, batch)
        self.batch_emb = nn.Embedding(self.n_batches, self.batch_emb_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + self.batch_emb_dim, 256),
            nn.ReLU(),
            nn.Linear(256, n_genes),
        )
        self.raw_theta = nn.Parameter(torch.zeros(n_genes))

        # Training-derived buffers persisted inside checkpoints for leak-free evaluation
        self.register_buffer(
            "batch_alt_fraction",
            torch.full((self.n_batches, self.n_snvs), 0.5, dtype=torch.float32),
        )
        self.register_buffer(
            "batch_basal_latent",
            torch.zeros((self.n_batches, self.latent_dim), dtype=torch.float32),
        )

    def encode(self, input_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden_representation = self.encoder(input_tensor)
        mean = self.encoder_mu(hidden_representation)
        log_variance = self.encoder_log_var(hidden_representation)
        return mean, log_variance

    def reparameterize(
        self, mean: torch.Tensor, log_variance: torch.Tensor
    ) -> torch.Tensor:
        std_dev = torch.exp(0.5 * log_variance)
        noise = torch.randn_like(std_dev)
        return mean + noise * std_dev

    def allele_coefficient(
        self,
        observed: torch.Tensor,
        batch_indices: torch.Tensor,
        snv_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Map non-zero alleles in {-1, +1} to per-batch zero-mean covered coefficients."""
        p = self.batch_alt_fraction[batch_indices, snv_indices]
        return torch.where(observed > 0, 2.0 * (1.0 - p), -2.0 * p).unsqueeze(1)

    def compute_delta_latent_from_bag(
        self,
        bag_indices: torch.Tensor,
        bag_offsets: torch.Tensor,
        bag_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Compute latent shifts from sparse CSR embedding-bag inputs."""
        weighted_emb = F.embedding_bag(
            bag_indices,
            self.snv_embedding.weight,
            offsets=bag_offsets,
            mode="sum",
            per_sample_weights=bag_weights,
        )
        return self.snv_proj(weighted_emb)

    def compute_delta_latent(
        self,
        G: torch.Tensor,
        batch_indices: torch.Tensor,
        pair_chunk: int = DEFAULT_PAIR_CHUNK,
    ) -> torch.Tensor:
        """Compute per-cell latent shifts from a {-1, 0, +1} SNV tensor."""
        del pair_chunk
        device = G.device
        batch_size = G.shape[0]
        batch_long = batch_indices.to(device=device, dtype=torch.long)
        nonzero_mask = G != 0
        nonzero_pairs = nonzero_mask.nonzero(as_tuple=False)
        if nonzero_pairs.numel() == 0:
            return torch.zeros(
                (batch_size, self.latent_dim),
                device=device,
                dtype=self.snv_embedding.weight.dtype,
            )

        cell_idx = nonzero_pairs[:, 0]
        snv_idx = nonzero_pairs[:, 1]
        weights = self.allele_coefficient(
            G[cell_idx, snv_idx], batch_long[cell_idx], snv_idx
        ).squeeze(1)
        counts = nonzero_mask.sum(dim=1, dtype=torch.long)
        offsets = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])
        return self.compute_delta_latent_from_bag(snv_idx, offsets, weights)

    @torch.no_grad()
    def decode_latent(
        self,
        z: torch.Tensor,
        batch_indices: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode latent states into negative-binomial gene expression parameters."""
        batch_long = batch_indices.to(device=z.device, dtype=torch.long)
        batch_embedding = self.batch_emb(batch_long)
        decoder_inp = torch.cat([z, batch_embedding], dim=1)
        mu = torch.exp(torch.clamp(self.decoder(decoder_inp), max=20.0))
        theta = F.softplus(self.raw_theta) + 1e-5
        return mu, theta

    @torch.no_grad()
    def decode_sparse(
        self,
        z: torch.Tensor,
        G: torch.Tensor,
        batch_indices: torch.Tensor,
        pair_chunk: int = DEFAULT_PAIR_CHUNK,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode basal latent + SNV perturbation into gene expression means."""
        batch_long = batch_indices.to(device=z.device, dtype=torch.long)
        z_basal = self.batch_basal_latent[batch_long]
        delta_latent = self.compute_delta_latent(G, batch_long, pair_chunk=pair_chunk)
        return self.decode_latent(z_basal + delta_latent, batch_long)

    @torch.no_grad()
    def decode_counterfactual_flip(
        self,
        z: torch.Tensor,
        allele_signs: torch.Tensor,
        snv_idx: int,
        batch_indices: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode single-cell counterfactual flip around observed RNA latent ``z``.

        Under the additive latent structural model ``z = u + delta_z(G)``, abducting
        the non-genetic single-cell background ``u = z - delta_z(G)`` and flipping
        only locus ``snv_idx`` (``+1 <-> -1``) yields ``z_ref = z`` and
        ``z_alt = z - 2 * sign(g) * (W e_j)`` while holding ``u``, batch, and all
        other loci fixed.
        """
        shift_vec = self.snv_proj(self.snv_embedding.weight[snv_idx].to(z.device))
        signs = torch.sign(allele_signs.to(device=z.device, dtype=z.dtype)).unsqueeze(1)
        z_alt = z - 2.0 * signs * shift_vec.unsqueeze(0)
        mu_ref, _ = self.decode_latent(z, batch_indices)
        mu_alt, _ = self.decode_latent(z_alt, batch_indices)
        return mu_ref, mu_alt

    def forward(
        self,
        z_target: torch.Tensor,
        bag_indices: torch.Tensor,
        bag_offsets: torch.Tensor,
        bag_weights: torch.Tensor,
        snv_l2_lambda: float = DEFAULT_SNV_L2_LAMBDA,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pred_delta = self.compute_delta_latent_from_bag(
            bag_indices, bag_offsets, bag_weights
        )
        mse_loss = (pred_delta - z_target).pow(2).sum(dim=1).mean()
        reg_loss = z_target.new_zeros(())
        if snv_l2_lambda > 0.0:
            projected = self.snv_proj(self.snv_embedding.weight)
            reg_loss = snv_l2_lambda * projected.pow(2).sum()
        total_loss = mse_loss + reg_loss
        return total_loss, mse_loss, reg_loss, pred_delta


def _csr_slice_to_bag(
    g_csr: sparse.csr_matrix,
    indices: np.ndarray,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sub = g_csr[indices]
    return (
        torch.from_numpy(sub.indices.astype(np.int64)).to(device, non_blocking=True),
        torch.from_numpy(sub.indptr[:-1].astype(np.int64)).to(device, non_blocking=True),
        torch.from_numpy(sub.data.astype(np.float32)).to(device, non_blocking=True),
    )


def train_snv_perturbation_model(
    model: nn.Module,
    rna_matrix: Union[torch.Tensor, np.ndarray, sparse.spmatrix],
    snv_matrix: Union[torch.Tensor, np.ndarray, sparse.spmatrix],
    batch_labels: torch.Tensor,
    num_epochs: int = 100,
    batch_size: int = 256,
    lr: float = 2e-3,
    device: Optional[torch.device] = None,
    clip_grad: float = 5.0,
    snv_l2_lambda: float = DEFAULT_SNV_L2_LAMBDA,
    n_basal_clusters: int = DEFAULT_N_BASAL_CLUSTERS,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    early_stop_patience: int = DEFAULT_EARLY_STOP_PATIENCE,
    world_size: int = 1,
    rank: int = 0,
    use_distributed: bool = False,
) -> nn.Module:
    """Train the basal-latent decoupled SNV model with per-SNV ridge and validation early stopping."""
    if device is None:
        device = get_device()
    if int(n_basal_clusters) < 1:
        raise ValueError(f"n_basal_clusters must be >= 1 (got {n_basal_clusters}).")

    target_model = model.module if isinstance(model, DistributedDataParallel) else model
    is_rank0 = (not use_distributed) or rank == 0

    batch_array = batch_labels.detach().cpu().numpy().astype(np.int64)
    n_cells = len(batch_array)
    rng_seed_tensor = torch.randint(0, 2**31 - 1, (2,), device=device, dtype=torch.int64)
    if use_distributed:
        dist.broadcast(rng_seed_tensor, src=0)
    split_seed, shuffle_seed = (
        int(rng_seed_tensor[0].item()),
        int(rng_seed_tensor[1].item()),
    )
    train_idx, val_idx = _stratified_train_val_split(
        batch_array, val_fraction=val_fraction, seed=split_seed
    )

    # Precompute frozen RNA encoder posterior means and library sizes once.
    target_model.eval()
    z_obs = _encode_latent_representation(
        model=target_model,
        rna_matrix=rna_matrix,
        device=device,
        batch_size=max(256, batch_size),
    ).numpy()
    log_umi = _row_log_umi(rna_matrix)

    # Fit coarse UMI-residualized macro-lineage clusters strictly on training cells.
    lineage_ids, k_eff = _assign_coarse_basal_clusters(
        z_obs=z_obs,
        log_umi=log_umi,
        train_indices=train_idx,
        n_basal_clusters=int(n_basal_clusters),
        seed=split_seed,
        device=device,
        use_distributed=use_distributed,
        rank=rank,
    )
    group_array = batch_array * k_eff + lineage_ids
    n_groups = target_model.n_batches * k_eff

    # Estimate per-batch and per-(batch, coarse cluster) basal latent means on training cells.
    batch_means = np.zeros((target_model.n_batches, target_model.latent_dim), dtype=np.float32)
    global_mean = z_obs[train_idx].mean(axis=0).astype(np.float32)
    for batch_id in range(target_model.n_batches):
        mask = batch_array[train_idx] == batch_id
        batch_means[batch_id] = (
            z_obs[train_idx[mask]].mean(axis=0).astype(np.float32)
            if np.any(mask)
            else global_mean
        )
    target_model.batch_basal_latent.copy_(torch.from_numpy(batch_means).to(device))

    z_target = _compute_umi_residualized_basal_target(
        z_obs=z_obs,
        log_umi=log_umi,
        group_array=group_array,
        train_indices=train_idx,
        n_groups=n_groups,
        k_clusters=k_eff,
        batch_means=batch_means,
    )

    # Estimate covered allele fractions on training cells per (batch, coarse cluster).
    g_csr = _to_csr_matrix(snv_matrix)
    p_batch = _estimate_batch_alt_fractions(
        g_csr, batch_array, train_idx, target_model.n_batches
    )
    target_model.batch_alt_fraction.copy_(torch.from_numpy(p_batch).to(device))
    p_group = _estimate_group_alt_fractions(
        g_csr, group_array, train_idx, p_batch, k_clusters=k_eff
    )
    g_centered = _build_centered_snv_csr(g_csr, group_array, p_group)

    z_target_gpu = torch.from_numpy(z_target).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, num_epochs), eta_min=lr * 0.05
    )

    if is_rank0:
        log(
            "[INFO] Basal-latent training: cells=%d (train=%d, val=%d), batch_size=%d, "
            "lr=%.6g, snv_l2_lambda=%.6g, n_basal_clusters=%d, patience=%d.",
            n_cells,
            len(train_idx),
            len(val_idx),
            batch_size,
            lr,
            snv_l2_lambda,
            k_eff,
            early_stop_patience,
        )

    has_val = val_idx.size > 0
    val_local_idx = val_idx[rank::world_size] if (use_distributed and has_val) else val_idx
    val_chunk_size = max(1024, batch_size)

    def eval_val_mse() -> float:
        target_model.eval()
        sq_sum = torch.zeros((), device=device, dtype=torch.float64)
        count = torch.zeros((), device=device, dtype=torch.float64)
        with torch.no_grad():
            for start in range(0, len(val_local_idx), val_chunk_size):
                sl = val_local_idx[start : start + val_chunk_size]
                bi, bo, bw = _csr_slice_to_bag(g_centered, sl, device)
                pred = target_model.compute_delta_latent_from_bag(bi, bo, bw)
                sq_sum += (pred - z_target_gpu[sl]).pow(2).sum().to(torch.float64)
                count += float(len(sl))
        if use_distributed:
            dist.all_reduce(sq_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(count, op=dist.ReduceOp.SUM)
        return float((sq_sum / count.clamp_min(1.0)).item())

    best_val = float("inf")
    best_state = {
        k: v.detach().cpu().clone() for k, v in target_model.state_dict().items()
    }
    best_epoch = 0
    bad_epochs = 0

    rng = np.random.default_rng(shuffle_seed)
    for epoch in range(1, num_epochs + 1):
        model.train()
        perm = train_idx[rng.permutation(len(train_idx))]
        if use_distributed:
            # Keep equal step counts across ranks for DDP synchronization.
            usable = (len(perm) // world_size) * world_size
            perm = perm[:usable][rank::world_size]

        epoch_totals = torch.zeros(4, device=device, dtype=torch.float64)
        n_seen = 0
        for start in range(0, len(perm), batch_size):
            sl = perm[start : start + batch_size]
            bi, bo, bw = _csr_slice_to_bag(g_centered, sl, device)
            zt = z_target_gpu[sl]

            loss, mse_loss, reg_loss, pred_delta = model(
                zt, bi, bo, bw, snv_l2_lambda=snv_l2_lambda
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if clip_grad is not None:
                nn.utils.clip_grad_norm_(trainable_params, max_norm=clip_grad)
            optimizer.step()

            bs_cur = len(sl)
            delta_norm_mean = torch.linalg.vector_norm(pred_delta.detach(), ord=2, dim=1).mean()
            epoch_totals[0] += float(loss.detach()) * bs_cur
            epoch_totals[1] += float(mse_loss.detach()) * bs_cur
            epoch_totals[2] += float(reg_loss.detach()) * bs_cur
            epoch_totals[3] += float(delta_norm_mean) * bs_cur
            n_seen += bs_cur

        scheduler.step()

        count_tensor = torch.tensor(float(n_seen), device=device, dtype=torch.float64)
        if use_distributed:
            dist.all_reduce(epoch_totals, op=dist.ReduceOp.SUM)
            dist.all_reduce(count_tensor, op=dist.ReduceOp.SUM)
        denom = max(1.0, float(count_tensor.item()))
        avg_loss = float(epoch_totals[0].item() / denom)
        avg_mse = float(epoch_totals[1].item() / denom)
        avg_reg = float(epoch_totals[2].item() / denom)
        avg_delta = float(epoch_totals[3].item() / denom)

        if has_val:
            val_mse = eval_val_mse()
            improved = val_mse < best_val - 1e-4
            if improved:
                best_val = val_mse
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in target_model.state_dict().items()
                }
                best_epoch = epoch
                bad_epochs = 0
            else:
                bad_epochs += 1

            if is_rank0 and (epoch == 1 or epoch % 5 == 0 or improved or bad_epochs >= early_stop_patience):
                log(
                    f"Epoch {epoch:03d} | Loss: {avg_loss:.4f} | TrainMSE: {avg_mse:.4f} | "
                    f"Reg: {avg_reg:.4f} | ValMSE: {val_mse:.4f} (best {best_val:.4f}@{best_epoch}) | "
                    f"||ΔZ||: {avg_delta:.4f}"
                )
            if bad_epochs >= early_stop_patience:
                if is_rank0:
                    log(
                        f"[INFO] Early stopping at epoch {epoch}; restoring best validation checkpoint from epoch {best_epoch} (ValMSE={best_val:.4f})."
                    )
                break
        else:
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in target_model.state_dict().items()
            }
            if is_rank0:
                log(
                    f"Epoch {epoch:03d} | Loss: {avg_loss:.4f} | TrainMSE: {avg_mse:.4f} | "
                    f"Reg: {avg_reg:.4f} | ||ΔZ||: {avg_delta:.4f}"
                )

    target_model.load_state_dict(best_state, strict=True)
    target_model.eval()
    return model


def main_run(
    adata_rna,
    adata_snv,
    ann_df,
    batch_size_train: int = 256,
    num_epochs: int = 100,
    latent_dim: int = 128,
    snv_emb_dim: int = DEFAULT_SNV_EMB_DIM,
    batch_emb_dim: int = 16,
    top_k_attention: int = 5000,
    attn_batch: int = 256,
    score_attn_batch: Optional[int] = None,
    score_cell_batch: Optional[int] = None,
    device: Optional[torch.device] = None,
    backbone_ckpt: Optional[str] = None,
    freeze_encoder: bool = True,
    gene_list_path: Optional[str] = None,
    marker_genes_top10_path: Optional[str] = None,
    model_ckpt: Optional[str] = None,
    eval_only: bool = False,
    result_folder: str = "./snv_result",
    celltype_key: str = "cell_cluster",
    pair_chunk: int = DEFAULT_PAIR_CHUNK,
    rna_batch_key: str = "batch",
    snv_batch_key: str = "sample",
    cluster_resolution: float = RESOLUTION,
    snv_l2_lambda: float = DEFAULT_SNV_L2_LAMBDA,
    n_basal_clusters: int = DEFAULT_N_BASAL_CLUSTERS,
):
    if not freeze_encoder:
        raise ValueError(
            "freeze_encoder=False is not supported; the RNA backbone is always frozen."
        )
    if int(n_basal_clusters) < 1:
        raise ValueError(f"n_basal_clusters must be >= 1 (got {n_basal_clusters}).")
    del score_attn_batch
    os.makedirs(result_folder, exist_ok=True)
    if backbone_ckpt is None:
        candidate_backbone = os.path.join(result_folder, "rna_backbone_pretrained.pt")
        if os.path.exists(candidate_backbone):
            backbone_ckpt = candidate_backbone
    use_distributed, rank, world_size, device = _setup_distributed_training(
        device=device
    )
    if score_cell_batch is None:
        score_cell_batch = attn_batch
    set_seed(42)
    is_rank0 = (not use_distributed) or rank == 0
    if is_rank0:
        log("=" * 50)
        log("[INFO] Start SNV perturbation workflow")
        log(
            "[INFO] Pretrain backbone: "
            + (backbone_ckpt if backbone_ckpt is not None else "None")
        )
        log(f"[INFO] Device: {device}")
        log(f"[INFO] Latent-contribution Top SNV number: {top_k_attention}")
        log(f"[INFO] Max epochs: {num_epochs}")
        log("[INFO] Formulation: basal-latent decoupling + per-batch covered-centered alleles")
        log(f"[INFO] SNV embedding dim: {snv_emb_dim}")
        log(f"[INFO] Per-SNV L2 ridge lambda: {snv_l2_lambda}")
        log(f"[INFO] Coarse basal clusters per sample: {n_basal_clusters}")
        log("=" * 50)

    if model_ckpt is None:
        model_ckpt = os.path.join(result_folder, "snv_perturbation_model.pt")

    eval_only = resolve_eval_only_checkpoint(eval_only, model_ckpt)
    checkpoint = load_snv_checkpoint(model_ckpt) if eval_only else None

    ann_df = _prepare_annotation_dataframe(ann_df, adata_snv.var_names)

    if marker_genes_top10_path is None:
        marker_genes_top10_path = os.path.join(
            result_folder, "cell_cluster_marker_genes_top10.csv"
        )

    batch_categories = None
    if checkpoint is not None:
        saved_metadata = checkpoint["metadata"]
        if saved_metadata["batch_key"] != rna_batch_key:
            raise ValueError(
                f"Checkpoint batch_key mismatch: saved={saved_metadata['batch_key']!r}, "
                f"current={rna_batch_key!r}."
            )
        if gene_list_path is not None:
            supplied_genes = np.load(gene_list_path, allow_pickle=False).tolist()
            if supplied_genes != saved_metadata["gene_names"]:
                raise ValueError(
                    "Provided gene list does not match the SNV checkpoint gene order."
                )
        adata_rna = align_adata_rna_with_genes(adata_rna, saved_metadata["gene_names"])
        batch_categories = saved_metadata["batch_categories"]
    else:
        if gene_list_path is None and backbone_ckpt is not None:
            gene_list_path = backbone_ckpt + ".genes.npy"
        if gene_list_path is not None:
            if not os.path.isfile(gene_list_path):
                raise FileNotFoundError(
                    f"Required pretrained gene list not found: {gene_list_path}. "
                    "Cannot verify the RNA feature order for backbone transfer."
                )
            pretrain_genes = np.load(gene_list_path, allow_pickle=False).tolist()
            adata_rna = align_adata_rna_with_genes(adata_rna, pretrain_genes)

    if (
        rna_batch_key in adata_rna.obs
        and not pd.api.types.is_categorical_dtype(adata_rna.obs[rna_batch_key])
    ):
        adata_rna.obs[rna_batch_key] = adata_rna.obs[rna_batch_key].astype("category")
    if snv_batch_key not in adata_snv.obs:
        log(
            "[WARN] SNV batch key '%s' not found in SNV AnnData.obs.",
            snv_batch_key,
        )

    (
        X_tensor,
        G_tensor,
        B_tensor,
        gene_names,
        snv_names,
        adata_rna,
        adata_snv,
        n_batches,
    ) = tensors_from_anndata(
        adata_rna,
        adata_snv,
        batch_key=rna_batch_key,
        dense=False,
        batch_categories=batch_categories,
    )
    if batch_categories is None:
        if rna_batch_key in adata_rna.obs:
            batch_series = adata_rna.obs[rna_batch_key]
            if batch_series.isna().any():
                raise ValueError(
                    f"RNA batch column {rna_batch_key!r} contains missing labels."
                )
            batch_categories = [str(value) for value in batch_series.cat.categories]
        else:
            batch_categories = []

    model_config = {
        "n_genes": len(gene_names),
        "n_snvs": len(snv_names),
        "latent_dim": latent_dim,
        "snv_emb_dim": snv_emb_dim,
        "n_batches": n_batches,
        "batch_emb_dim": batch_emb_dim,
    }
    if not np.isfinite(snv_l2_lambda) or snv_l2_lambda < 0.0:
        raise ValueError("snv_l2_lambda must be finite and greater than or equal to 0.")

    checkpoint_metadata = make_checkpoint_metadata(
        gene_names, snv_names, rna_batch_key, batch_categories, model_config
    )
    if checkpoint is not None:
        validate_checkpoint_metadata(checkpoint["metadata"], checkpoint_metadata)
        log(
            "[INFO] Checkpoint gene/SNV identities, feature order, batch mapping and model configuration verified."
        )

    model = SNVPerturbationModel(**model_config)
    if backbone_ckpt is not None and not eval_only:
        model = safe_load_backbone_into_snv_model(model, backbone_ckpt, device=device)
        _load_backbone_batch_embedding(model, backbone_ckpt, device=device)
    _freeze_rna_backbone(model)

    model = model.to(device)
    if is_rank0:
        log_model_parameter_summary(model)

    if use_distributed and not eval_only:
        model = DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            output_device=device.index if device.type == "cuda" else None,
        )
        if is_rank0:
            log(
                f"[INFO] Using DistributedDataParallel with world size {world_size} (rank {rank})"
            )

    if eval_only:
        state = _strip_distributed_prefix(checkpoint["model_state_dict"])
        target_model = model.module if isinstance(model, DistributedDataParallel) else model
        target_model.load_state_dict(state, strict=True)
        del state, checkpoint
        target_model.eval()
        if is_rank0:
            log(f"[INFO] Loaded model checkpoint from {model_ckpt} for evaluation.")
    else:
        model = train_snv_perturbation_model(
            model,
            rna_matrix=X_tensor,
            snv_matrix=G_tensor,
            batch_labels=B_tensor,
            num_epochs=num_epochs,
            batch_size=batch_size_train,
            lr=2e-3,
            device=device,
            clip_grad=5.0,
            snv_l2_lambda=snv_l2_lambda,
            n_basal_clusters=n_basal_clusters,
            world_size=world_size,
            rank=rank,
            use_distributed=use_distributed,
        )

        if dist.is_initialized():
            dist.barrier()

        if is_rank0:
            ckpt_dir = os.path.dirname(model_ckpt)
            if ckpt_dir:
                os.makedirs(ckpt_dir, exist_ok=True)
            state = (
                model.module.state_dict()
                if isinstance(model, DistributedDataParallel)
                else model.state_dict()
            )
            state = _strip_distributed_prefix(state)
            save_snv_checkpoint(model_ckpt, state, checkpoint_metadata)
            _save_snv_name_array(
                model_ckpt + ".snvs.npy", snv_names, "initial model SNV list"
            )
            log(f"[INFO] Saved trained model checkpoint to {model_ckpt}")

    if dist.is_initialized():
        dist.barrier()
    if isinstance(model, DistributedDataParallel):
        model = model.module
        model.to(device)
        if is_rank0:
            log("[INFO] Detached model from DistributedDataParallel")

    if dist.is_initialized():
        dist.barrier()

    log("=" * 50)

    top_snv_names = []
    if is_rank0:
        log("[INFO] Compute mean latent flip contribution per SNV")
        top_snv_df = rank_snvs_by_latent_contribution(
            model,
            X_tensor,
            G_tensor,
            adata_snv,
            top_k=top_k_attention,
            batch_size=attn_batch,
            pair_chunk=pair_chunk,
            device=device,
        )
        screening_path = os.path.join(result_folder, "top_snv_attention.csv")
        top_snv_df.to_csv(screening_path, index=False)
        log(
            "[INFO] Saved latent-contribution ranking to backward-compatible path "
            f"{screening_path}"
        )
        top_snv_names = top_snv_df["SNV"].tolist()

    if dist.is_available() and dist.is_initialized():
        obj = [top_snv_names]
        dist.broadcast_object_list(obj, src=0)
        top_snv_names = obj[0] or []

    if not top_snv_names:
        log(
            "[WARN] No SNVs passed the latent-contribution prefilter; "
            "skipping per-cell SNV scoring."
        )
    else:
        top_snv_indices = [adata_snv.var_names.get_loc(name) for name in top_snv_names]
        log("[INFO] Scoring per-cell perturbation for top latent-contribution SNVs.")
        per_cell_snv_scores = batch_score_snvs_by_cell(
            model,
            X_tensor,
            G_tensor,
            B_tensor,
            snv_indices=top_snv_indices,
            snv_names=top_snv_names,
            cell_ids=adata_snv.obs_names.tolist(),
            device=device,
            cell_batch=attn_batch,
            pair_chunk=pair_chunk,
        )
        per_cell_scores_path = os.path.join(
            result_folder, "snv_perturbation_scores_by_cell.csv"
        )
        if is_rank0:
            per_cell_snv_scores.to_csv(per_cell_scores_path, index=False)
        log(f"[INFO] Saved per-cell SNV perturbation scores to {per_cell_scores_path}")

    log("[INFO] Score selected SNVs counterfactually (sparse)")

    if is_rank0:
        log(
            "[INFO] Encoding RNA profiles with the model encoder to obtain batch-corrected latents."
        )
        adata_rna.obsm["X_latent"] = (
            _encode_latent_representation(
                model=model,
                rna_matrix=X_tensor,
                device=device,
                batch_size=attn_batch,
            )
            .cpu()
            .numpy()
        )

    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank = 0
        world_size = 1

    if rank == 0:
        log("[INFO] Clustering cells and identifying marker genes.")
        cluster_cells(
            adata_rna,
            marker_genes_path=marker_genes_top10_path,
            result_folder=result_folder,
            celltype_key=celltype_key,
            resolution=cluster_resolution,
        )

    if dist.is_available() and dist.is_initialized():
        if rank == 0:
            labels = adata_rna.obs[celltype_key].astype(str).tolist()
        else:
            labels = None
        obj = [labels]
        dist.broadcast_object_list(obj, src=0)
        labels = obj[0]
        adata_rna.obs[celltype_key] = pd.Categorical(labels)
        dist.barrier()

    by_ct = score_by_celltype(
        model,
        adata_rna,
        adata_snv,
        ann_df,
        celltype_key=celltype_key,
        top_k_attention=top_k_attention,
        attn_batch=attn_batch,
        device=device,
        cell_batch=score_cell_batch,
        pair_chunk=pair_chunk,
        batch_key=rna_batch_key,
        rank_snvs_fn=rank_snvs_by_latent_contribution,
        batch_categories=batch_categories,
    )
    if is_rank0:
        all_screening = pd.concat(
            [celltype_result[0] for celltype_result in by_ct.values()], axis=0
        )
        all_scores = pd.concat(
            [celltype_result[1] for celltype_result in by_ct.values()], axis=0
        )
        screening_by_ct_path = os.path.join(
            result_folder, "top_snv_attention_by_celltype.csv"
        )
        scores_by_ct_path = os.path.join(
            result_folder, "snv_perturbation_scores_by_celltype.csv"
        )
        all_scores, cooccurrence_audit = filter_highly_cooccurring_snvs_by_celltype(
            all_scores=all_scores,
            adata_snv=adata_snv,
            adata_rna=adata_rna,
            celltype_key=celltype_key,
            sample_key=snv_batch_key,
        )
        cooccurrence_audit_path = os.path.join(
            result_folder, "snv_cooccurrence_dedup_removed.csv"
        )
        cooccurrence_audit.to_csv(cooccurrence_audit_path, index=False)
        log(
            "[INFO] Saved SNV co-occurrence de-duplication audit to %s",
            cooccurrence_audit_path,
        )
        all_scores = _normalise_score_column_minmax(
            all_scores,
            SCORE_COLUMN,
            output_column=f"{SCORE_COLUMN}_norm",
        )
        all_scores = _normalise_score_column_minmax(
            all_scores,
            COSINE_DISTANCE_SCORE_COLUMN,
            output_column=f"{COSINE_DISTANCE_SCORE_COLUMN}_norm",
        )
        all_screening.to_csv(screening_by_ct_path, index=False)
        all_scores.to_csv(scores_by_ct_path, index=False)
        final_snv_names = list(dict.fromkeys(all_scores["SNV"].astype(str).tolist()))
        if not eval_only:
            _save_snv_name_array(
                model_ckpt + ".final_snvs.npy",
                final_snv_names,
                "final scored SNV list",
            )

        log("[INFO] Saved snv_perturbation_scores.")

        log("[INFO] Aggregating per-cell perturbation coefficients.")
        score_column = SCORE_COLUMN
        log("[INFO] Using SNV score column: %s", score_column)
        adata_snv_aligned, adata_rna_aligned, celltypes = _align_celltypes_for_scores(
            adata_snv, adata_rna, celltype_key
        )
        grouped_scores = _prepare_celltype_score_lookup(all_scores, score_column)
        secondary_score_column = (
            COSINE_DISTANCE_SCORE_COLUMN
            if score_column == "score_euclidean"
            else "score_euclidean"
        )
        grouped_scores_secondary = None
        if secondary_score_column in all_scores.columns:
            grouped_scores_secondary = _prepare_celltype_score_lookup(
                all_scores, secondary_score_column
            )
        else:
            log(
                "[WARN] Secondary SNV score column '%s' is missing; only primary perturbation scores will be exported.",
                secondary_score_column,
            )
        cell_perturbation_df = compute_cell_perturbation_scores(
            adata_snv=adata_snv_aligned,
            celltypes=celltypes,
            grouped_scores=grouped_scores,
            score_column=score_column,
            result_folder=result_folder,
            grouped_scores_secondary=grouped_scores_secondary,
            secondary_score_column=secondary_score_column,
        )
        if is_rank0:
            plot_cell_perturbation_umap(
                adata_rna=adata_rna_aligned,
                perturbation_df=cell_perturbation_df,
                result_folder=result_folder,
                celltype_key=celltype_key,
                adata_snv=adata_snv_aligned,
                rasterized=True,
                output_filename="cell_perturbation_and_celltype_umap.pdf",
            )
    _cleanup_distributed()


def _cleanup_distributed() -> None:
    """Synchronize and tear down distributed process groups if active."""
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def main(argv: Optional[Iterable[str]] = None) -> None:
    """Command-line entry point for executing the SNV perturbation workflow."""
    parser = argparse.ArgumentParser(
        prog="prismsnv snv_effect",
        description=(
            "Train or evaluate the SNV perturbation model using aligned RNA and barcode-by-SNV AnnData inputs. "
            "Exports latent-contribution SNV rankings, perturbation scores, and downstream plots for functional effect analysis."
        ),
    )
    parser.add_argument(
        "-y",
        "--yaml",
        "--config",
        dest="yaml_path",
        metavar="CONFIG",
        help="Path to YAML configuration file containing all script options.",
    )
    parser.add_argument(
        "yaml_path_pos",
        nargs="?",
        metavar="CONFIG",
        help="Positional alternative for the YAML configuration file path.",
    )
    args = parser.parse_args(argv)

    yaml_path = args.yaml_path or args.yaml_path_pos
    if yaml_path is None:
        parser.error("A YAML configuration path must be provided.")

    with open(yaml_path, "r", encoding="utf-8") as yaml_handle:
        yaml_full = yaml.safe_load(yaml_handle) or {}

    yaml_config = yaml_full.get("snv_eff", yaml_full)

    result_folder = yaml_config.get(
        "result_folder", yaml_full.get("result_folder", "./snv_result")
    )
    os.makedirs(result_folder, exist_ok=True)

    adata_snv_path = yaml_config.get("adata_snv")
    ann_csv_path = yaml_config.get("ann_csv")
    if isinstance(ann_csv_path, str):
        ann_csv_path = ann_csv_path.strip() or None
    if adata_snv_path is None:
        parser.error("adata_snv path must be provided in YAML.")

    adata_rna_path = os.path.join(result_folder, "finetune_aligned.h5ad")
    min_cnt = yaml_config.get("min_cnt", 100)
    n_top = yaml_config.get("n_top", 50)
    batch_size_train = yaml_config.get("batch_size_train", 256)
    num_epochs = yaml_config.get("num_epochs", 100)
    latent_dim = yaml_config.get("latent_dim", 128)
    snv_emb_dim = yaml_config.get("snv_emb_dim", DEFAULT_SNV_EMB_DIM)
    top_k_attention = yaml_config.get("top_k_attention", 5000)
    attn_batch = yaml_config.get("attn_batch", 256)
    score_cell_batch = yaml_config.get("score_cell_batch", attn_batch)
    snv_l2_lambda = yaml_config.get("snv_l2_lambda", DEFAULT_SNV_L2_LAMBDA)
    n_basal_clusters = yaml_config.get("n_basal_clusters", DEFAULT_N_BASAL_CLUSTERS)
    celltype_key = yaml_config.get("celltype_key", "cell_cluster")
    cluster_resolution = yaml_config.get("cluster_resolution", RESOLUTION)
    try:
        snv_l2_lambda = float(snv_l2_lambda)
    except (TypeError, ValueError):
        parser.error("snv_l2_lambda must be a numeric value.")
    if not np.isfinite(snv_l2_lambda) or snv_l2_lambda < 0.0:
        parser.error("snv_l2_lambda must be finite and greater than or equal to 0.")
    try:
        cluster_resolution = float(cluster_resolution)
    except (TypeError, ValueError):
        parser.error("cluster_resolution must be a numeric value greater than 0.")
    if cluster_resolution <= 0.0:
        parser.error("cluster_resolution must be greater than 0.")
    for freeze_key in ("freeze_encoder", "freeze_backbone"):
        if freeze_key in yaml_config and yaml_config[freeze_key] is not None:
            if not bool(yaml_config[freeze_key]):
                parser.error(
                    f"{freeze_key}=false is not supported; the RNA backbone is always frozen."
                )
    eval_only = bool(yaml_config.get("eval_only", False))
    device_name = yaml_config.get("device")
    try:
        score_cell_batch = int(score_cell_batch)
    except (TypeError, ValueError):
        parser.error("score_cell_batch must be an integer value greater than 0.")
    if score_cell_batch <= 0:
        parser.error("score_cell_batch must be greater than 0.")
    try:
        min_cnt = int(min_cnt)
        n_top = int(n_top)
        batch_size_train = int(batch_size_train)
        num_epochs = int(num_epochs)
        latent_dim = int(latent_dim)
        snv_emb_dim = int(snv_emb_dim)
        top_k_attention = int(top_k_attention)
        attn_batch = int(attn_batch)
        n_basal_clusters = int(n_basal_clusters)
    except (TypeError, ValueError):
        parser.error(
            "min_cnt, n_top, batch_size_train, num_epochs, latent_dim, snv_emb_dim, "
            "top_k_attention, attn_batch, and n_basal_clusters must be integer values."
        )
    for int_key, int_value in (
        ("min_cnt", min_cnt),
        ("n_top", n_top),
        ("batch_size_train", batch_size_train),
        ("latent_dim", latent_dim),
        ("snv_emb_dim", snv_emb_dim),
        ("top_k_attention", top_k_attention),
        ("attn_batch", attn_batch),
        ("n_basal_clusters", n_basal_clusters),
    ):
        if int_value <= 0:
            parser.error(
                f"{int_key} must be an integer greater than 0 (got {int_value})."
            )
    if not eval_only and num_epochs <= 0:
        parser.error(
            f"num_epochs must be an integer greater than 0 (got {num_epochs})."
        )

    pre_train_cfg = yaml_full.get("pre_train", {})
    pre_train_training_cfg = (
        pre_train_cfg.get("training", {}) if isinstance(pre_train_cfg, dict) else {}
    )
    rna_batch_key = (
        pre_train_training_cfg.get("batch_key", "batch")
        if isinstance(pre_train_training_cfg, dict)
        else "batch"
    )
    batch_emb_dim = (
        yaml_config.get("batch_emb_dim")
        if "batch_emb_dim" in yaml_config
        else pre_train_training_cfg.get("batch_emb_dim", 16)
    )
    try:
        batch_emb_dim = int(batch_emb_dim)
    except (TypeError, ValueError):
        parser.error("batch_emb_dim must be an integer value greater than 0.")
    if batch_emb_dim <= 0:
        parser.error("batch_emb_dim must be greater than 0.")
    snv_batch_key = yaml_config.get("batch_key", "sample")
    if isinstance(rna_batch_key, str):
        rna_batch_key = rna_batch_key.strip() or "batch"
    if isinstance(snv_batch_key, str):
        snv_batch_key = snv_batch_key.strip() or "sample"
    device = torch.device(device_name) if device_name else None

    _use_distributed, _rank, _world_size, device = _setup_distributed_training(
        device=device
    )

    is_distributed = (
        dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    )
    rank = dist.get_rank() if is_distributed else 0

    if is_distributed:
        if rank == 0:
            adata_snv = read_h5ad(adata_snv_path)
            adata_snv = filter_snv_by_counts(
                adata_snv, min_cnt=min_cnt, n_top=n_top, result_folder=result_folder
            )
            adata_snv = _filter_snv_to_standard_chromosomes(adata_snv)
            kept_snv_names = adata_snv.var_names.tolist()
        else:
            kept_snv_names = None

        obj = [kept_snv_names]
        dist.broadcast_object_list(obj, src=0)
        kept_snv_names = obj[0] or []

        if rank != 0:
            adata_snv = read_h5ad(adata_snv_path)
            adata_snv = adata_snv[:, kept_snv_names].copy()
    else:
        adata_snv = read_h5ad(adata_snv_path)
        adata_snv = filter_snv_by_counts(
            adata_snv, min_cnt=min_cnt, n_top=n_top, result_folder=result_folder
        )
        adata_snv = _filter_snv_to_standard_chromosomes(adata_snv)
    adata_rna = read_h5ad(adata_rna_path)
    if ann_csv_path is None:
        ann_df = None
        if rank == 0:
            log(
                "[INFO] ann_csv is not provided; annotation metadata fields will be left empty."
            )
    else:
        ann_df = _read_annotation_table(ann_csv_path)

    main_run(
        adata_rna,
        adata_snv,
        ann_df,
        batch_size_train=batch_size_train,
        num_epochs=num_epochs,
        latent_dim=latent_dim,
        snv_emb_dim=snv_emb_dim,
        batch_emb_dim=batch_emb_dim,
        top_k_attention=top_k_attention,
        attn_batch=attn_batch,
        score_cell_batch=score_cell_batch,
        device=device,
        eval_only=eval_only,
        result_folder=result_folder,
        celltype_key=celltype_key,
        cluster_resolution=cluster_resolution,
        rna_batch_key=rna_batch_key,
        snv_batch_key=snv_batch_key,
        snv_l2_lambda=snv_l2_lambda,
        n_basal_clusters=n_basal_clusters,
    )
    log("[INFO] Finished all workflow!")


if __name__ == "__main__":
    main()
