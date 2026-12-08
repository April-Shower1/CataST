import os
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


SVD_METHODS = {"auto", "exact", "randomized"}
EMPTY_CLUSTER_STRATEGIES = {"farthest", "random", "keep"}
CLUSTER_METHODS = {"kmeans", "metis", "agglomerative", "gmm"}


def _choice(value, valid_values, default):
    value = str(value).lower()
    return value if value in valid_values else default


class AnchorBasedSharedPriorInitializer:
    """Build initial-period shared-prior anchors from an [N, T] node-time matrix."""

    def __init__(self, save_path: str = "shared_prior_anchors.pt", num_iters: int = 50, seed: int = 42, n_init: int = 10,
                 empty_cluster_strategy: str = "farthest", svd_method: str = "auto", svd_oversample: int = 16,
                 svd_niter: int = 2, cluster_method: str = "kmeans"):
        self.save_path = save_path
        self.num_iters = int(num_iters)
        self.seed = int(seed)
        self.n_init = max(1, int(n_init))
        self.empty_cluster_strategy = _choice(empty_cluster_strategy, EMPTY_CLUSTER_STRATEGIES, "farthest")
        self.svd_method = _choice(svd_method, SVD_METHODS, "auto")
        self.svd_oversample = max(0, int(svd_oversample))
        self.svd_niter = max(0, int(svd_niter))
        self.cluster_method = _choice(cluster_method, CLUSTER_METHODS, "kmeans")

    @staticmethod
    def _pad_last_dim(x: torch.Tensor, target_dim: int) -> torch.Tensor:
        if x.shape[-1] >= target_dim:
            return x[..., :target_dim]
        return torch.cat([x, x.new_zeros(*x.shape[:-1], target_dim - x.shape[-1])], dim=-1)

    @staticmethod
    def _squared_distances(x: torch.Tensor, anchor_coordinates: torch.Tensor) -> torch.Tensor:
        return torch.cdist(x, anchor_coordinates, p=2).pow(2)

    @staticmethod
    def truncated_svd(X: torch.Tensor, rank: int, method: str = "auto", oversample: int = 16,
                      niter: int = 2) -> Tuple[torch.Tensor, torch.Tensor]:
        method = _choice(method, SVD_METHODS, "auto")
        X_work = X.detach().float()
        min_dim = min(X_work.shape)
        target_rank = min(max(1, int(rank)), min_dim)
        q = min(min_dim, target_rank + max(0, int(oversample)))

        use_exact = method == "exact" or (method == "auto" and (q >= min_dim or X_work.numel() <= 10_000_000))
        if use_exact:
            U, S, _ = torch.linalg.svd(X_work, full_matrices=False)
            return U[:, :target_rank], S[:target_rank]

        U, S, _ = torch.pca_lowrank(X_work, q=q, center=False, niter=max(0, int(niter)))
        return U[:, :target_rank], S[:target_rank]

    def _init_centroids(self, x: torch.Tensor, num_clusters: int, generator: torch.Generator) -> torch.Tensor:
        num_nodes, feature_dim = x.shape
        anchor_coordinates = x.new_empty(num_clusters, feature_dim)
        first_idx = torch.randint(num_nodes, (1,), device=x.device, generator=generator)
        anchor_coordinates[0] = x[first_idx.item()]
        closest_sq = self._squared_distances(x, anchor_coordinates[:1]).squeeze(-1)

        for cluster_id in range(1, num_clusters):
            total = closest_sq.sum()
            if total <= torch.finfo(closest_sq.dtype).eps:
                next_idx = torch.randint(num_nodes, (1,), device=x.device, generator=generator).item()
            else:
                next_idx = torch.multinomial(closest_sq / total, 1, generator=generator).item()
            anchor_coordinates[cluster_id] = x[next_idx]
            next_sq = self._squared_distances(x, anchor_coordinates[cluster_id:cluster_id + 1]).squeeze(-1)
            closest_sq = torch.minimum(closest_sq, next_sq)
        return anchor_coordinates

    def _reset_empty_centroids(self, x: torch.Tensor, anchor_coordinates: torch.Tensor, assignments: torch.Tensor,
                               distances_sq: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        if self.empty_cluster_strategy == "keep":
            return anchor_coordinates

        empty_clusters = [i for i in range(anchor_coordinates.shape[0]) if not torch.any(assignments == i)]
        if not empty_clusters:
            return anchor_coordinates

        num_nodes = x.shape[0]
        used = torch.zeros(num_nodes, dtype=torch.bool, device=x.device)
        closest_sq = distances_sq.gather(1, assignments.unsqueeze(1)).squeeze(1)
        reset_centroids = anchor_coordinates.clone()

        for cluster_id in empty_clusters:
            if self.empty_cluster_strategy == "random":
                candidate = torch.randint(num_nodes, (1,), device=x.device, generator=generator).item()
            else:
                scores = closest_sq.masked_fill(used, -1.0)
                candidate = int(scores.argmax().item())
                if used[candidate]:
                    candidate = torch.randint(num_nodes, (1,), device=x.device, generator=generator).item()
            reset_centroids[cluster_id] = x[candidate]
            used[candidate] = True
        return reset_centroids

    def _kmeans_once(self, x: torch.Tensor, num_clusters: int,
                     generator: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        anchor_coordinates = self._init_centroids(x, num_clusters, generator)
        assignments = torch.full((x.shape[0],), -1, dtype=torch.long, device=x.device)

        for _ in range(max(1, self.num_iters)):
            distances_sq = self._squared_distances(x, anchor_coordinates)
            next_assignments = distances_sq.argmin(dim=-1)
            next_centroids = anchor_coordinates.clone()
            for cluster_id in range(num_clusters):
                mask = next_assignments == cluster_id
                if mask.any():
                    next_centroids[cluster_id] = x[mask].mean(dim=0)

            next_centroids = self._reset_empty_centroids(x, next_centroids, next_assignments, distances_sq, generator)
            if torch.equal(next_assignments, assignments) and torch.allclose(next_centroids, anchor_coordinates):
                anchor_coordinates = next_centroids
                break
            assignments = next_assignments
            anchor_coordinates = next_centroids

        distances_sq = self._squared_distances(x, anchor_coordinates)
        assignments = distances_sq.argmin(dim=-1)
        counts = torch.bincount(assignments, minlength=num_clusters)
        inertia = distances_sq.gather(1, assignments.unsqueeze(1)).sum()
        return anchor_coordinates, assignments, inertia, int((counts == 0).sum().item())

    def _kmeans(self, x: torch.Tensor, num_clusters: int) -> Tuple[torch.Tensor, torch.Tensor]:
        _, feature_dim = x.shape
        best_centroids = best_assignments = None
        best_inertia = best_empty_count = None

        for restart_id in range(self.n_init):
            generator = torch.Generator(device=x.device)
            generator.manual_seed(self.seed + restart_id)
            anchor_coordinates, assignments, inertia, empty_count = self._kmeans_once(x, num_clusters, generator)
            inertia_value = float(inertia.item())
            is_better = (best_inertia is None or empty_count < best_empty_count
                         or (empty_count == best_empty_count and inertia_value < best_inertia))
            if is_better:
                best_centroids, best_assignments = anchor_coordinates, assignments
                best_inertia, best_empty_count = inertia_value, empty_count

        return self._pad_last_dim(best_centroids, feature_dim), best_assignments

    @staticmethod
    def _centroids_from_assignments(
        x: torch.Tensor,
        assignments: torch.Tensor,
        num_clusters: int,
    ) -> torch.Tensor:
        anchor_coordinates = x.new_zeros(num_clusters, x.shape[1])
        counts = torch.bincount(assignments, minlength=num_clusters)
        anchor_coordinates.index_add_(0, assignments, x)
        nonempty = counts > 0
        anchor_coordinates[nonempty] = anchor_coordinates[nonempty] / counts[nonempty].to(x.dtype).unsqueeze(1)
        if not nonempty.all():
            fallback = x.mean(dim=0)
            anchor_coordinates[~nonempty] = fallback
        return anchor_coordinates

    def _metis(
        self,
        x: torch.Tensor,
        num_clusters: int,
        edge_index,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        if edge_index is None:
            raise ValueError("METIS clustering requires the first-period edge_index.")
        try:
            import pymetis
        except ImportError as exc:
            raise ImportError("cluster_method='metis' requires pymetis.") from exc

        edges = torch.as_tensor(edge_index, dtype=torch.long).cpu()
        if edges.ndim != 2 or edges.shape[0] != 2:
            raise ValueError(f"edge_index must have shape [2, E], got {tuple(edges.shape)}")
        adjacency = [set() for _ in range(x.shape[0])]
        for source, target in edges.t().tolist():
            if source == target or source < 0 or target < 0:
                continue
            if source >= len(adjacency) or target >= len(adjacency):
                continue
            adjacency[source].add(target)
            adjacency[target].add(source)
        adjacency = [sorted(neighbors) for neighbors in adjacency]
        partition = pymetis.part_graph(
            num_clusters,
            adjacency=adjacency,
            options=pymetis.Options(seed=self.seed),
        )
        assignments = torch.as_tensor(partition.vertex_part, dtype=torch.long, device=x.device)
        anchor_coordinates = self._centroids_from_assignments(x, assignments, num_clusters)
        metadata = {"metis_edge_cuts": torch.tensor(int(partition.edge_cuts), dtype=torch.long)}
        return anchor_coordinates, assignments, metadata

    def _agglomerative(
        self,
        x: torch.Tensor,
        num_clusters: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        from sklearn.cluster import AgglomerativeClustering

        labels = AgglomerativeClustering(
            n_clusters=num_clusters,
            linkage="ward",
        ).fit_predict(x.detach().cpu().numpy())
        assignments = torch.as_tensor(labels, dtype=torch.long, device=x.device)
        anchor_coordinates = self._centroids_from_assignments(x, assignments, num_clusters)
        return anchor_coordinates, assignments

    def _gmm(
        self,
        x: torch.Tensor,
        num_clusters: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        from sklearn.mixture import GaussianMixture

        model = GaussianMixture(
            n_components=num_clusters,
            covariance_type="diag",
            max_iter=max(100, self.num_iters),
            n_init=self.n_init,
            reg_covar=1e-6,
            random_state=self.seed,
        )
        labels = model.fit_predict(x.detach().cpu().numpy())
        assignments = torch.as_tensor(labels, dtype=torch.long, device=x.device)
        anchor_coordinates = self._centroids_from_assignments(x, assignments, num_clusters)
        return anchor_coordinates, assignments

    def _cluster(
        self,
        x: torch.Tensor,
        num_clusters: int,
        edge_index=None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        if self.cluster_method == "metis":
            return self._metis(x, num_clusters, edge_index)
        if self.cluster_method == "agglomerative":
            anchor_coordinates, assignments = self._agglomerative(x, num_clusters)
        elif self.cluster_method == "gmm":
            anchor_coordinates, assignments = self._gmm(x, num_clusters)
        else:
            anchor_coordinates, assignments = self._kmeans(x, num_clusters)
        return anchor_coordinates, assignments, {}

    def fit(self, X: torch.Tensor, num_anchors: int, svd_rank=None, edge_index=None) -> Dict[str, torch.Tensor]:
        svd_rank = int(num_anchors if svd_rank is None else svd_rank)
        U, S = self.truncated_svd(X, svd_rank, method=self.svd_method,
                                  oversample=self.svd_oversample, niter=self.svd_niter)
        aligned_prior_coordinates = F.normalize(self._pad_last_dim(U[:, :svd_rank], svd_rank), p=2, dim=-1)
        singular_values = self._pad_last_dim(S[:svd_rank], svd_rank)
        anchor_coordinates, assignments, cluster_metadata = self._cluster(
            aligned_prior_coordinates,
            num_anchors,
            edge_index=edge_index,
        )
        result = {
            "aligned_prior_coordinates": aligned_prior_coordinates.detach().cpu(),
            "singular_values": singular_values.detach().cpu(),
            "anchor_coordinates": anchor_coordinates.detach().cpu(),
            "assignments": assignments.detach().cpu(),
            "num_anchors": torch.tensor(num_anchors, dtype=torch.long),
            "svd_rank": torch.tensor(svd_rank, dtype=torch.long),
            "cluster_method": self.cluster_method,
        }
        result.update(cluster_metadata)

        if self.save_path:
            save_dir = os.path.dirname(os.path.abspath(self.save_path))
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
            torch.save(result, self.save_path)
        return result
