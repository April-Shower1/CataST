import os
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

ANCHOR_TOKEN_INITS = {"normal", "randn", "default", "zero", "zeros"}


def _choice(value, valid_values, default):
    value = str(value).lower()
    return value if value in valid_values else default


def _cfg(config, name):
    return getattr(config, name, {}) or {}


def _param(value, cfg, key, default=None):
    return value if value is not None else cfg.get(key, default)


class AnchorBasedSharedPriorRepresentation(nn.Module):
    """Construct Eq. (5)'s initial anchor representations from the shared prior."""

    def __init__(
        self,
        num_anchors: int,
        d_model: int,
        anchor_coordinate_dim: int,
        init_mode: str = "normal",
        use_anchor_coordinate_prior: bool = True,
    ):
        super().__init__()
        init_mode = _choice(init_mode, ANCHOR_TOKEN_INITS, "normal")
        self.use_anchor_coordinate_prior = bool(use_anchor_coordinate_prior)
        if init_mode in {"normal", "randn", "default"}:
            learnable_anchor_tokens = torch.randn(num_anchors, d_model) * 0.02
        else:
            learnable_anchor_tokens = torch.zeros(num_anchors, d_model)
        self.learnable_anchor_tokens = nn.Parameter(learnable_anchor_tokens)
        self.anchor_projection = nn.Sequential(
            nn.Linear(anchor_coordinate_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, anchor_coordinates: torch.Tensor) -> torch.Tensor:
        projected_anchors = self.anchor_projection(anchor_coordinates)
        if not self.use_anchor_coordinate_prior:
            projected_anchors = torch.zeros_like(projected_anchors)
        return self.learnable_anchor_tokens + projected_anchors


class SpatioTemporalBackbone(nn.Module):
    """Lightweight MLP backbone that encodes row spatio-temporal features."""

    def __init__(self, input_len: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_len, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PointwiseProjection(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, activate: bool = True):
        super().__init__()
        self.proj = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.activate = bool(activate)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.proj(x)
        if self.activate:
            x = self.activation(x)
        x = self.dropout(x)
        return x.transpose(1, 2)


class _MultiHeadCrossAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1,
                 projection_dropout=None, projection_activate: bool = True):
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = self._valid_num_heads(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.scale = self.head_dim ** -0.5

        proj_dropout = dropout if projection_dropout is None else float(projection_dropout)
        self.q_proj = PointwiseProjection(d_model, proj_dropout, projection_activate)
        self.k_proj = PointwiseProjection(d_model, proj_dropout, projection_activate)
        self.v_proj = PointwiseProjection(d_model, proj_dropout, projection_activate)
        self.out_proj = PointwiseProjection(d_model, proj_dropout, projection_activate)
        self.dropout = nn.Dropout(dropout)

    def _valid_num_heads(self, num_heads: int) -> int:
        num_heads = max(1, int(num_heads))
        while self.d_model % num_heads != 0 and num_heads > 1:
            num_heads -= 1
        return num_heads

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        return x.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        need_weights: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        q = self._shape(self.q_proj(query))
        k = self._shape(self.k_proj(key))
        v = self._shape(self.v_proj(value))

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(logits, dim=-1)
        attn_for_output = self.dropout(attn)
        out = torch.matmul(attn_for_output, v)
        out = out.transpose(1, 2).contiguous().view(query.shape[0], query.shape[1], self.d_model)
        out = self.out_proj(out)

        weights = attn.mean(dim=1) if need_weights else None
        return out, weights


class AnchorGuidedSpatioTemporalCalibration(nn.Module):
    """Bidirectional anchor-node interaction in Eqs. (7)-(8)."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1,
                 projection_dropout=None, projection_activate: bool = True, ablation: str = "none"):
        super().__init__()
        self.ablation = str(ablation or "none").lower()
        self.node_context_norm = nn.LayerNorm(d_model, bias=False)
        self.calibration_query_norm = nn.LayerNorm(d_model, bias=False)
        self.contextualized_anchor_norm = nn.LayerNorm(d_model, bias=False)
        self.node_to_anchor_attention = _MultiHeadCrossAttention(d_model,num_heads,dropout,
            projection_dropout=projection_dropout,
            projection_activate=projection_activate
        )
        self.anchor_to_node_attention = _MultiHeadCrossAttention(d_model,num_heads,dropout,
            projection_dropout=projection_dropout,
            projection_activate=projection_activate
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        prior_injected_features: torch.Tensor,
        initial_anchor_representations: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = prior_injected_features.shape[0]
        anchor_representations = initial_anchor_representations.unsqueeze(0).expand(
            batch_size, -1, -1
        )

        # Anchor Contextualization: nodes -> anchors, Eq. (7).
        if self.ablation in {"no_anchor_update", "no_bidirectional", "no_bidirectional_attention"}:
            contextualized_anchor_representations = anchor_representations
        else:
            normalized_node_features = self.node_context_norm(prior_injected_features)
            anchor_context, _ = self.node_to_anchor_attention(
                anchor_representations,
                normalized_node_features,
                normalized_node_features,
                need_weights=False,
            )
            contextualized_anchor_representations = (
                anchor_representations + self.dropout(anchor_context)
            )

        # Anchor-Guided Calibration: anchors -> nodes, Eq. (8).
        if self.ablation in {"no_node_update", "no_bidirectional", "no_bidirectional_attention"}:
            calibrated_features = prior_injected_features
            node_anchor_associations = prior_injected_features.new_full(
                (
                    batch_size,
                    prior_injected_features.shape[1],
                    anchor_representations.shape[1],
                ),
                1.0 / max(int(anchor_representations.shape[1]), 1),
            )
            return (
                calibrated_features,
                node_anchor_associations,
                contextualized_anchor_representations,
            )

        normalized_anchors = self.contextualized_anchor_norm(
            contextualized_anchor_representations
        )
        calibration, node_anchor_associations = self.anchor_to_node_attention(
            self.calibration_query_norm(prior_injected_features),
            normalized_anchors,
            normalized_anchors,
        )
        calibrated_features = prior_injected_features + self.dropout(calibration)
        return (
            calibrated_features,
            node_anchor_associations,
            contextualized_anchor_representations,
        )


class BottleneckResidualAdapter(nn.Module):
    """One bottleneck residual expert from Eq. (12)."""

    def __init__(self, d_model: int, bottleneck_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model, bias=False),
            nn.Linear(d_model, bottleneck_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim, d_model)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AnchorConditionedAdaptation(nn.Module):
    """Node-anchor association conditioned expert routing and adaptation."""

    def __init__(self, d_model: int, num_anchors: int, bottleneck_dim: int, num_experts: int, top_k: int = 1,
                 dropout: float = 0.1, dispatch_mode: str = "sparse", use_entropy_feature: bool = True):
        super().__init__()
        self.d_model = int(d_model)
        self.num_anchors = int(num_anchors)
        self.bottleneck_dim = int(bottleneck_dim)
        self.top_k = max(1, min(int(top_k), int(num_experts)))
        self.dropout = float(dropout)
        self.dispatch_mode = str(dispatch_mode).lower()
        self.use_entropy_feature = bool(use_entropy_feature)
        self.accumulate_into_output = False

        router_dim = d_model + num_anchors + 1 + 1 + 2
        self.expert_router = nn.Sequential(
            nn.LayerNorm(router_dim, bias=False),
            nn.Linear(router_dim, num_experts),
        )
        self.experts = nn.ModuleList(
            [
                BottleneckResidualAdapter(d_model, bottleneck_dim, dropout)
                for _ in range(num_experts)
            ]
        )

    @property
    def num_experts(self) -> int:
        return len(self.experts)

    def _dense_dispatch(
        self,
        calibrated_features: torch.Tensor,
        topk_probs: torch.Tensor,
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        expert_outputs = torch.stack(
            [expert(calibrated_features) for expert in self.experts], dim=2
        )
        gather_index = topk_indices.unsqueeze(-1).expand(
            -1, -1, -1, calibrated_features.shape[-1]
        )
        selected = torch.gather(expert_outputs, dim=2, index=gather_index)
        return (selected * topk_probs.unsqueeze(-1)).sum(dim=2)

    def _sparse_dispatch(
        self,
        calibrated_features: torch.Tensor,
        topk_probs: torch.Tensor,
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        flat_h = calibrated_features.reshape(-1, calibrated_features.shape[-1])
        flat_probs = topk_probs.reshape(-1, topk_probs.shape[-1])
        flat_indices = topk_indices.reshape(-1, topk_indices.shape[-1])
        flat_output = flat_h.clone() if self.accumulate_into_output else flat_h.new_zeros(flat_h.shape)

        for expert_id, expert in enumerate(self.experts):
            token_idx, slot_idx = (flat_indices == expert_id).nonzero(as_tuple=True)
            if token_idx.numel() == 0:
                continue
            expert_out = expert(flat_h.index_select(0, token_idx))
            expert_out = expert_out * flat_probs[token_idx, slot_idx].unsqueeze(-1)
            flat_output.index_add_(0, token_idx, expert_out)

        return flat_output.view_as(calibrated_features)

    def forward(
        self,
        calibrated_features: torch.Tensor,
        node_anchor_associations: torch.Tensor,
        node_age=None,
        norm_stats=None,
    ) -> torch.Tensor:
        if node_age is None:
            node_age = calibrated_features.new_zeros(
                calibrated_features.shape[0], calibrated_features.shape[1], 1
            )
        if norm_stats is None:
            norm_stats = calibrated_features.new_zeros(
                calibrated_features.shape[0], calibrated_features.shape[1], 2
            )

        association_entropy = -(
            node_anchor_associations * torch.log(node_anchor_associations + 1e-8)
        ).sum(dim=-1, keepdim=True)
        if not self.use_entropy_feature:
            association_entropy = torch.zeros_like(association_entropy)
        routing_features = torch.cat(
            [
                calibrated_features,
                node_anchor_associations,
                association_entropy,
                node_age,
                norm_stats,
            ],
            dim=-1,
        )
        routing_logits = self.expert_router(routing_features)
        routing_probabilities = torch.softmax(routing_logits, dim=-1)

        top_k = max(1, min(self.top_k, self.num_experts))
        topk_probs, topk_indices = torch.topk(
            routing_probabilities, k=top_k, dim=-1
        )
        topk_probs = topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + 1e-8)

        if self.dispatch_mode == "dense":
            expert_correction = self._dense_dispatch(
                calibrated_features, topk_probs, topk_indices
            )
            adapted_features = calibrated_features + expert_correction
        else:
            expert_correction = self._sparse_dispatch(
                calibrated_features, topk_probs, topk_indices
            )
            adapted_features = (
                expert_correction
                if self.accumulate_into_output
                else calibrated_features + expert_correction
            )

        return adapted_features


class Predictor(nn.Module):
    """Layer-normalized output projection in Eq. (15)."""

    def __init__(self, d_model: int, pred_len: int, norm_type: str = "layernorm"):
        super().__init__()
        norm_type = str(norm_type or "layernorm").lower()
        if norm_type in {"layernorm", "ln", "default"}:
            norm = nn.LayerNorm(d_model)
        else:
            norm = nn.Identity()
        self.proj = nn.Sequential(norm,nn.Linear(d_model, pred_len))

    def forward(self, adapted_features: torch.Tensor, raw_input=None) -> torch.Tensor:
        return self.proj(adapted_features)


class CataST(nn.Module):
    """Calibrate-then-adapt model organized by the paper's three-stage pipeline."""

    ANCHOR_RATIO = 0.2

    def __init__(
        self,
        config=None,
        input_len=None,
        pred_len=None,
        num_anchors=None,
        d_model=None,
        anchor_coordinates=None,
        num_heads=None,
        num_experts=None,
        bottleneck_dim=None,
        dropout=None,
        num_active_experts=None,
        adaptation_enabled=None,
        allow_random_anchor_coordinates=None,
    ):
        super().__init__()
        self.args = config

        model_cfg = _cfg(config, "model")
        shared_prior_cfg = _cfg(config, "anchor_based_shared_prior")
        calibration_cfg = _cfg(config, "anchor_guided_calibration")
        adaptation_cfg = _cfg(config, "anchor_conditioned_adaptation")
        local_residual_cfg = _cfg(config, "local_residual")

        self.input_len = int(
            _param(input_len, model_cfg, "input_len", getattr(config, "x_len", 12))
        )
        self.pred_len = int(
            _param(pred_len, model_cfg, "pred_len", getattr(config, "y_len", 12))
        )
        self.d_model = int(_param(d_model, model_cfg, "d_model", 128))
        dropout = float(
            _param(dropout, model_cfg, "dropout", getattr(config, "dropout", 0.1))
        )

        self.num_anchors = int(
            num_anchors
            or self._compute_num_anchors_from_initial_period_nodes(config)
        )
        self.svd_rank = int(
            shared_prior_cfg.get("svd_rank", self.num_anchors)
        )
        num_heads = int(_param(num_heads, calibration_cfg, "num_heads", 4))

        self.adaptation_enabled = bool(
            _param(adaptation_enabled, adaptation_cfg, "enabled", True)
        )
        num_experts = int(_param(num_experts, adaptation_cfg, "num_experts", 4))
        bottleneck_dim = int(
            _param(
                bottleneck_dim,
                adaptation_cfg,
                "bottleneck_dim",
                max(16, self.d_model // 4),
            )
        )
        num_active_experts = int(
            _param(num_active_experts, adaptation_cfg, "top_k", 1)
        )
        dispatch_mode = str(adaptation_cfg.get("dispatch_mode", "sparse"))
        use_entropy_feature = bool(
            adaptation_cfg.get("use_entropy_feature", True)
        )

        resolved_anchor_coordinates = self._resolve_anchor_coordinates(
            anchor_coordinates=anchor_coordinates,
            shared_prior_cfg=shared_prior_cfg,
            allow_random_anchor_coordinates=allow_random_anchor_coordinates,
        )
        self.register_buffer(
            "anchor_coordinates", resolved_anchor_coordinates.float()
        )
        aligned_prior_coordinates = self._resolve_aligned_prior_coordinates(
            shared_prior_cfg
        )
        self.register_buffer(
            "aligned_prior_coordinates", aligned_prior_coordinates.float()
        )
        self.use_aligned_node_prior = bool(
            shared_prior_cfg.get("use_aligned_prior_coordinates", True)
        )

        self.backbone = SpatioTemporalBackbone(self.input_len, self.d_model, dropout)
        self.prior_injected_node_encoder = nn.Sequential(
            nn.LayerNorm(self.svd_rank, bias=False),
            nn.Linear(self.svd_rank, self.d_model),
        )
        nn.init.normal_(
            self.prior_injected_node_encoder[-1].weight, mean=0.0, std=0.02
        )
        nn.init.zeros_(self.prior_injected_node_encoder[-1].bias)
        self.prior_injection_scale = nn.Parameter(
            torch.tensor(
                float(shared_prior_cfg.get("prior_injection_init_scale", 0.1))
            )
        )

        # (1) Anchor-Based Shared Prior Representation.
        self.shared_prior_representation = AnchorBasedSharedPriorRepresentation(
            num_anchors=self.num_anchors,
            d_model=self.d_model,
            anchor_coordinate_dim=self.anchor_coordinates.shape[-1],
            init_mode=shared_prior_cfg.get("anchor_token_init", "normal"),
            use_anchor_coordinate_prior=bool(
                shared_prior_cfg.get("use_anchor_coordinate_prior", True)
            ),
        )

        # (2) Anchor-Guided Spatio-Temporal Calibration.
        self.anchor_guided_calibration = AnchorGuidedSpatioTemporalCalibration(
            d_model=self.d_model,
            num_heads=num_heads,
            dropout=float(calibration_cfg.get("dropout", dropout)),
            projection_dropout=calibration_cfg.get("projection_dropout"),
            projection_activate=bool(
                calibration_cfg.get("projection_activate", True)
            ),
            ablation=calibration_cfg.get("ablation", "none"),
        )

        # (3) Anchor-Conditioned Adaptation.
        self.anchor_conditioned_adaptation = (
            AnchorConditionedAdaptation(
                d_model=self.d_model,
                num_anchors=self.num_anchors,
                bottleneck_dim=bottleneck_dim,
                num_experts=num_experts,
                top_k=num_active_experts,
                dropout=dropout,
                dispatch_mode=dispatch_mode,
                use_entropy_feature=use_entropy_feature,
            )
            if self.adaptation_enabled
            else None
        )
        if self.anchor_conditioned_adaptation is not None:
            self.anchor_conditioned_adaptation.accumulate_into_output = bool(
                adaptation_cfg.get("accumulate_into_output", False)
            )
        self.predictor = Predictor(
            self.d_model,
            self.pred_len,
            norm_type=model_cfg.get("predictor_norm", "layernorm"),
        )
        self.local_residual_enabled = bool(
            local_residual_cfg.get("enabled", True)
        )
        if self.local_residual_enabled:
            self.local_residual_projection = nn.Linear(
                self.input_len, self.d_model
            )
            if bool(local_residual_cfg.get("zero_init", True)):
                nn.init.zeros_(self.local_residual_projection.weight)
                nn.init.zeros_(self.local_residual_projection.bias)
            self.local_residual_scale = nn.Parameter(
                torch.tensor(float(local_residual_cfg.get("init_scale", 1.0)))
            )
        else:
            self.local_residual_projection = None
            self.register_parameter("local_residual_scale", None)

        self.cache_latest_outputs = bool(
            model_cfg.get("cache_latest_outputs", False)
        )
        self.latest_node_anchor_associations = None
        self.latest_contextualized_anchor_representations = None
        self.num_nodes = int(getattr(config, "base_node_size", 0) or 0)

    @classmethod
    def _compute_num_anchors_from_initial_period_nodes(cls, config) -> int:
        shared_prior_cfg = _cfg(config, "anchor_based_shared_prior")
        fixed_num_anchors = shared_prior_cfg.get("num_anchors")
        if fixed_num_anchors is not None:
            return int(fixed_num_anchors)

        anchor_ratio = float(
            shared_prior_cfg.get("anchor_ratio", cls.ANCHOR_RATIO)
        )
        for key in ("base_node_size", "init_graph_size", "graph_size"):
            node_count = getattr(config, key, None)
            if node_count is not None:
                return max(1, int(float(node_count) * anchor_ratio))
        return 1

    def _random_anchor_coordinates(self, shared_prior_cfg) -> torch.Tensor:
        seed = int(
            shared_prior_cfg.get("random_anchor_coordinate_seed", 42)
        )
        std = float(
            shared_prior_cfg.get("random_anchor_coordinate_std", 0.02)
        )
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        return torch.randn(
            self.num_anchors, self.svd_rank, generator=generator
        ) * std

    def _resolve_anchor_coordinates(
        self,
        anchor_coordinates,
        shared_prior_cfg,
        allow_random_anchor_coordinates,
    ) -> torch.Tensor:
        if anchor_coordinates is not None:
            return self._coerce_anchor_coordinates(anchor_coordinates)

        if bool(shared_prior_cfg.get("randomize_anchor_coordinates", False)):
            return self._random_anchor_coordinates(shared_prior_cfg)

        shared_prior_path = shared_prior_cfg.get(
            "shared_prior_path", "shared_prior_anchors.pt"
        )
        if shared_prior_path and os.path.exists(shared_prior_path):
            payload = torch.load(shared_prior_path, map_location="cpu")
            anchor_coordinates = payload.get("anchor_coordinates", None)
            if anchor_coordinates is not None:
                return self._coerce_anchor_coordinates(anchor_coordinates)
            if not bool(
                shared_prior_cfg.get("strict_anchor_coordinates", True)
            ):
                return self._random_anchor_coordinates(shared_prior_cfg)

        allow_random = bool(
            shared_prior_cfg.get("allow_random_anchor_coordinates", False)
            if allow_random_anchor_coordinates is None
            else allow_random_anchor_coordinates
        )
        if not allow_random:
            raise FileNotFoundError(
                f"Shared-prior anchor file was not found at {shared_prior_path}. "
                "Run AnchorBasedSharedPriorInitializer.fit(...) first or pass "
                "anchor_coordinates."
            )
        return self._random_anchor_coordinates(shared_prior_cfg)

    def _resolve_aligned_prior_coordinates(
        self, shared_prior_cfg
    ) -> torch.Tensor:
        shared_prior_path = shared_prior_cfg.get(
            "shared_prior_path", "shared_prior_anchors.pt"
        )
        if not shared_prior_path or not os.path.exists(shared_prior_path):
            return torch.empty(0, self.svd_rank)

        payload = torch.load(shared_prior_path, map_location="cpu")
        aligned_prior_coordinates = payload.get("aligned_prior_coordinates", None)
        if aligned_prior_coordinates is None:
            return torch.empty(0, self.svd_rank)

        aligned_prior_coordinates = aligned_prior_coordinates.detach().float()
        return aligned_prior_coordinates

    def _coerce_anchor_coordinates(
        self, anchor_coordinates: torch.Tensor
    ) -> torch.Tensor:
        anchor_coordinates = anchor_coordinates.detach().float()
        rows, cols = anchor_coordinates.shape
        if rows != self.num_anchors:
            if rows > self.num_anchors:
                anchor_coordinates = anchor_coordinates[: self.num_anchors]
            else:
                pad_rows = anchor_coordinates.new_zeros(
                    self.num_anchors - rows, cols
                )
                anchor_coordinates = torch.cat(
                    [anchor_coordinates, pad_rows], dim=0
                )
        if cols != self.svd_rank:
            if cols > self.svd_rank:
                anchor_coordinates = anchor_coordinates[:, : self.svd_rank]
            else:
                pad_cols = anchor_coordinates.new_zeros(
                    self.num_anchors, self.svd_rank - cols
                )
                anchor_coordinates = torch.cat(
                    [anchor_coordinates, pad_cols], dim=-1
                )
        return anchor_coordinates

    def _aligned_prior_coordinates_for_nodes(
        self, num_nodes: int, device, dtype
    ) -> torch.Tensor:
        if self.aligned_prior_coordinates.numel() == 0:
            return torch.zeros(
                num_nodes, self.svd_rank, device=device, dtype=dtype
            )

        aligned_coordinates = self.aligned_prior_coordinates.to(
            device=device, dtype=dtype
        )
        if aligned_coordinates.shape[0] >= num_nodes:
            return aligned_coordinates[:num_nodes]

        pad = aligned_coordinates.new_zeros(
            num_nodes - aligned_coordinates.shape[0], self.svd_rank
        )
        return torch.cat([aligned_coordinates, pad], dim=0)

    def _encode_prior_injected_nodes(
        self,
        spatio_temporal_features: torch.Tensor,
        num_nodes: int,
        device,
        dtype,
    ) -> torch.Tensor:
        """Inject aligned shared-prior coordinates as described by Eq. (6)."""
        prior_injected_features = spatio_temporal_features
        if self.use_aligned_node_prior:
            aligned_prior_coordinates = self._aligned_prior_coordinates_for_nodes(
                num_nodes,
                device=device,
                dtype=dtype,
            )
            projected_node_priors = self.prior_injected_node_encoder(
                aligned_prior_coordinates
            )
            batched_node_priors = projected_node_priors.unsqueeze(0).expand(
                prior_injected_features.shape[0], -1, -1
            )
            prior_injected_features = (
                prior_injected_features
                + self.prior_injection_scale * batched_node_priors
            )
        return prior_injected_features

    def forward_dense(
        self,
        x: torch.Tensor,
        node_age=None,
        norm_stats=None,
        return_intermediates: bool = False,
    ) -> Dict[str, torch.Tensor]:
        spatio_temporal_features = self.backbone(x)

        # (1) Anchor-Based Shared Prior Representation, Eq. (5).
        initial_anchor_representations = self.shared_prior_representation(
            self.anchor_coordinates
        )

        # (2a) Prior-Injected Node Encoder, Eq. (6).
        prior_injected_features = self._encode_prior_injected_nodes(
            spatio_temporal_features,
            num_nodes=x.shape[1],
            device=x.device,
            dtype=x.dtype,
        )

        # (2b-c) Anchor Contextualization and Anchor-Guided Calibration,
        # Eqs. (7)-(8).
        (
            calibrated_features,
            node_anchor_associations,
            contextualized_anchor_representations,
        ) = self.anchor_guided_calibration(
            prior_injected_features,
            initial_anchor_representations,
        )

        # (3) Anchor-Conditioned Adaptation, Eqs. (10)-(13).
        if self.anchor_conditioned_adaptation is not None:
            adapted_features = self.anchor_conditioned_adaptation(
                calibrated_features,
                node_anchor_associations,
                node_age=node_age,
                norm_stats=norm_stats,
            )
        else:
            adapted_features = calibrated_features

        # Local residual shortcut, Eq. (14).
        if self.local_residual_projection is not None:
            local_residual = self.local_residual_projection(x)
            adapted_features = torch.addcmul(
                adapted_features,
                local_residual,
                self.local_residual_scale,
            )

        # Prediction, Eq. (15).
        prediction = self.predictor(adapted_features, raw_input=x)
        out = {
            "prediction": prediction,
            "node_anchor_associations": node_anchor_associations,
            "contextualized_anchor_representations": (
                contextualized_anchor_representations
            ),
        }
        if return_intermediates:
            out["spatio_temporal_features"] = spatio_temporal_features
            out["prior_injected_features"] = prior_injected_features
            out["calibrated_features"] = calibrated_features
        return out

    def _cache_latest_outputs(self, out: Dict[str, torch.Tensor]) -> None:
        if not self.cache_latest_outputs:
            self.latest_node_anchor_associations = None
            self.latest_contextualized_anchor_representations = None
            return

        self.latest_node_anchor_associations = out[
            "node_anchor_associations"
        ].detach().cpu()
        self.latest_contextualized_anchor_representations = out[
            "contextualized_anchor_representations"
        ].detach().cpu()

    def forward(
        self,
        x,
        adj=None,
        node_age=None,
        norm_stats=None,
        return_dict=None,
        return_intermediates: bool = False,
    ):
        if torch.is_tensor(x):
            out = self.forward_dense(
                x,
                node_age=node_age,
                norm_stats=norm_stats,
                return_intermediates=return_intermediates,
            )
            self._cache_latest_outputs(out)
            if return_dict or return_intermediates:
                return out
            return out["prediction"]

        num_nodes = self._infer_pyg_num_nodes(x, adj)
        dense_x = x.x.reshape(-1, num_nodes, self.input_len)

        if node_age is None and hasattr(x, "node_age"):
            node_age = x.node_age.reshape(-1, num_nodes, 1)
        if norm_stats is None and hasattr(x, "norm_stats"):
            norm_stats = x.norm_stats.reshape(-1, num_nodes, 2)

        out = self.forward_dense(
            dense_x,
            node_age=node_age,
            norm_stats=norm_stats,
            return_intermediates=return_intermediates,
        )
        self._cache_latest_outputs(out)

        if return_dict or return_intermediates:
            return out
        return out["prediction"].reshape(-1, self.pred_len)

    def _infer_pyg_num_nodes(self, batch, adj) -> int:
        if adj is not None:
            return int(adj.shape[0])
        batch_ptr = getattr(batch, "ptr", None)
        if batch_ptr is not None and batch_ptr.numel() > 1:
            num_graphs = int(batch_ptr.numel() - 1)
            total_nodes = int(batch.num_nodes)
            if total_nodes % num_graphs != 0:
                raise ValueError(
                    "CataST requires equal node counts within a PyG batch."
                )
            return total_nodes // num_graphs
        if getattr(batch, "num_nodes", None) is not None:
            return int(batch.num_nodes)
        if self.num_nodes > 0:
            return self.num_nodes
        return int(getattr(self.args, "graph_size", 0) or getattr(self.args, "base_node_size", 1))

    def count_parameters(self):
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger = getattr(self.args, "logger", None)
        if logger is not None:
            logger.info(f"Total Parameters: {total_params}")
            logger.info(f"Trainable Parameters: {trainable_params}")
        else:
            print(f"Total Parameters: {total_params}")
            print(f"Trainable Parameters: {trainable_params}")

    def get_regularization_loss(self) -> torch.Tensor:
        reference = next(self.parameters())
        return reference.new_zeros(())

    def freeze_for_continual_learning(self):
        continual = _cfg(self.args, "continual")
        freeze_backbone = bool(continual.get("freeze_backbone", True))
        backbone_unfreeze = str(continual.get("backbone_unfreeze", "none")).lower()
        freeze_shared_prior = bool(
            continual.get("freeze_shared_prior_representation", False)
        )
        freeze_calibration = bool(
            continual.get("freeze_anchor_guided_calibration", True)
        )
        freeze_predictor = bool(continual.get("freeze_predictor", True))

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            if backbone_unfreeze in {"layernorm", "norm"}:
                for module in self.backbone.modules():
                    if isinstance(module, nn.LayerNorm):
                        for p in module.parameters():
                            p.requires_grad = True

        if freeze_shared_prior:
            for p in self.shared_prior_representation.parameters():
                p.requires_grad = False

        if freeze_calibration:
            for p in self.anchor_guided_calibration.parameters():
                p.requires_grad = False

        if freeze_predictor:
            for p in self.predictor.parameters():
                p.requires_grad = False

        if self.anchor_conditioned_adaptation is not None:
            for expert in self.anchor_conditioned_adaptation.experts:
                for p in expert.parameters():
                    p.requires_grad = True
            for p in self.anchor_conditioned_adaptation.expert_router.parameters():
                p.requires_grad = True

    def expand_adaptive_params(self, new_num_nodes):
        self.num_nodes = max(int(self.num_nodes), int(new_num_nodes))
