"""Self-contained idse-HE model implementation.

This is a clean, device-agnostic implementation of the architecture described in
Yu et al. (Journal of Biomedical Informatics 131, 104098, 2022).
It keeps the published dimensions and two-layer heterogeneous aggregation.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class HetAgg(nn.Module):
    def __init__(
        self,
        hidden: int = 1024,
        D_n: int = 1020,
        S_n: int = 5599,
        dropout: float = 0.1,
        alpha: float = 0.02,
        mpnn_feature: torch.Tensor | None = None,
        fpt_feature: torch.Tensor | None = None,
        drug_se_train: torch.Tensor | None = None,
        se_drug_train: torch.Tensor | None = None,
    ):
        super().__init__()
        self.embed_d = hidden
        self.D_n = D_n
        self.S_n = S_n
        self.dim = hidden // 2
        self.drug_dim = 617
        self.fpt_dim = 128

        # Projection and reconstruction layers.
        self.Wd = nn.Linear(hidden, self.dim)
        self.Ws = nn.Linear(hidden, self.dim)
        self.bnd = nn.BatchNorm1d(hidden)
        self.bns = nn.BatchNorm1d(hidden)

        # First heterogeneous aggregation layer.
        self.Gd = nn.Linear(hidden + self.drug_dim + self.fpt_dim, hidden)
        self.Gs = nn.Linear(2 * hidden, hidden)
        self.bd = nn.BatchNorm1d(hidden + self.drug_dim + self.fpt_dim)
        self.bs = nn.BatchNorm1d(2 * hidden)

        # Second heterogeneous aggregation layer.
        self.Gd2 = nn.Linear(hidden + self.drug_dim + self.fpt_dim, hidden)
        self.Gs2 = nn.Linear(2 * hidden, hidden)
        self.bd2 = nn.BatchNorm1d(hidden + self.drug_dim + self.fpt_dim)
        self.bs2 = nn.BatchNorm1d(2 * hidden)

        # Raw feature projections.
        self.Fd = nn.Linear(self.drug_dim, self.dim)
        self.Fs = nn.Linear(hidden, hidden)
        self.Ft = nn.Linear(self.fpt_dim, self.dim)

        self.se_feature = nn.Parameter(torch.empty(S_n, hidden))
        nn.init.normal_(self.se_feature, mean=0.0, std=0.1)

        self.act = nn.LeakyReLU(alpha)
        self.dropout = dropout

        # These tensors are fold-specific constants. register_buffer moves them
        # with the model and avoids treating them as trainable parameters.
        if mpnn_feature is not None:
            self.register_buffer("drug_feature", mpnn_feature.float())
        else:
            self.drug_feature = None
        if fpt_feature is not None:
            self.register_buffer("fpt_feature", fpt_feature.float())
        else:
            self.fpt_feature = None
        if drug_se_train is not None:
            self.register_buffer("drug_se_train", drug_se_train.float())
        else:
            self.drug_se_train = None
        if se_drug_train is not None:
            self.register_buffer("se_drug_train", se_drug_train.float())
        else:
            self.se_drug_train = None

    def init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.1)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _aggregate(self, node_type: int, drug_agg: torch.Tensor, se_agg: torch.Tensor):
        if node_type in (1, 3):
            aggregated = self.drug_se_train @ se_agg
            x = torch.cat((self.drug_feature, aggregated, self.fpt_feature), dim=1)
            if node_type == 1:
                x = self.bd(x)
                return self.act(self.Gd(x))
            x = self.bd2(x)
            return self.act(self.Gd2(x))

        aggregated = self.se_drug_train @ drug_agg
        x = torch.cat((self.se_feature, aggregated), dim=1)
        if node_type == 2:
            x = self.bs(x)
            return self.act(self.Gs(x))
        x = self.bs2(x)
        return self.act(self.Gs2(x))

    def forward(self) -> torch.Tensor:
        drug_embedding = self.Fd(self.drug_feature)
        se_embedding = self.Fs(self.se_feature)
        fpt_embedding = self.Ft(self.fpt_feature)

        drug_embedding = torch.cat((drug_embedding, fpt_embedding), dim=1)
        drug_embedding = F.dropout(drug_embedding, p=self.dropout, training=self.training)
        se_embedding = F.dropout(se_embedding, p=self.dropout, training=self.training)

        drug_t = self._aggregate(1, drug_embedding, se_embedding)
        se_t = self._aggregate(2, drug_embedding, se_embedding)

        drug_t = F.dropout(drug_t, p=self.dropout, training=self.training)
        se_t = F.dropout(se_t, p=self.dropout, training=self.training)

        drug_e = self._aggregate(3, drug_t, se_t)
        se_e = self._aggregate(4, drug_t, se_t)

        drug_e = F.dropout(drug_e, p=self.dropout, training=self.training)
        se_e = F.dropout(se_e, p=self.dropout, training=self.training)

        drug_embeddings = self.Wd(self.bnd(drug_e))
        se_embeddings = self.Ws(self.bns(se_e))
        return drug_embeddings @ se_embeddings.T
