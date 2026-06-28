"""
gnn/model.py — heterogeneous Graph Attention Network edge classifier.

Architecture (per the thesis spec)
----------------------------------
  * ``HeteroConv`` wrapping a ``GATConv`` per (forward + reverse) edge type
  * 3 message-passing layers, hidden dim 128, 4 attention heads, dropout 0.3
  * ELU non-linearities; per-node-type lazy input projection (the four node
    kinds have different feature dimensions)
  * An edge decoder MLP that scores every forward-relation edge from the
    concatenation of its endpoint embeddings plus a learned relation embedding,
    producing a logit -> ``sigmoid`` -> edge risk score in [0, 1].

Task: edge-level binary classification (privilege-escalation / lateral-movement
risk vs benign). Trained with weighted BCE to handle the rare positive class.

torch / torch_geometric are imported at module load; this module is only
imported on the GNN path. The rest of the package never imports it directly.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, HeteroConv

from ..core import constants as C
from .data import relations_with_reverse, supervised_relations

Relation = Tuple[str, str, str]


class HeteroGATEncoder(nn.Module):
    """Stack of HeteroConv(GATConv) layers producing per-node embeddings."""

    def __init__(self, hidden_dim: int = 128, num_layers: int = 3,
                 heads: int = 4, dropout: float = 0.3):
        super().__init__()
        self.dropout = dropout
        self.num_layers = num_layers
        relations = relations_with_reverse()

        self.convs = nn.ModuleList()
        for layer in range(num_layers):
            # Last layer collapses heads (concat=False) to keep hidden_dim stable.
            concat = layer < num_layers - 1
            out_per_head = hidden_dim // heads if concat else hidden_dim
            conv = HeteroConv(
                {
                    rel: GATConv(
                        (-1, -1), out_per_head, heads=heads, concat=concat,
                        add_self_loops=False, dropout=dropout,
                    )
                    for rel in relations
                },
                aggr="sum",
            )
            self.convs.append(conv)

    def forward(self, x_dict: Dict[str, torch.Tensor],
                edge_index_dict: Dict[Relation, torch.Tensor]) -> Dict[str, torch.Tensor]:
        for i, conv in enumerate(self.convs):
            x_dict = conv(x_dict, edge_index_dict)
            if i < self.num_layers - 1:
                x_dict = {k: F.dropout(F.elu(v), p=self.dropout, training=self.training)
                          for k, v in x_dict.items()}
        return x_dict


class EdgeDecoder(nn.Module):
    """Scores a forward-relation edge from endpoint embeddings + relation id."""

    def __init__(self, hidden_dim: int = 128, num_relations: int = 6,
                 rel_emb_dim: int = 16):
        super().__init__()
        self.rel_emb = nn.Embedding(num_relations, rel_emb_dim)
        self.mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + rel_emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, h_src: torch.Tensor, h_dst: torch.Tensor,
                rel_id: int) -> torch.Tensor:
        if h_src.numel() == 0:
            return torch.zeros((0,), device=h_src.device)
        rel = self.rel_emb(torch.full((h_src.size(0),), rel_id,
                                      dtype=torch.long, device=h_src.device))
        z = torch.cat([h_src, h_dst, rel], dim=-1)
        return self.mlp(z).squeeze(-1)


class CloudGraphSecGNN(nn.Module):
    """Full model: heterogeneous GAT encoder + per-edge risk decoder."""

    def __init__(self, hidden_dim: int = 128, num_layers: int = 3,
                 heads: int = 4, dropout: float = 0.3):
        super().__init__()
        self.encoder = HeteroGATEncoder(hidden_dim, num_layers, heads, dropout)
        self.sup_relations: List[Relation] = supervised_relations()
        self.rel_to_id = {rel: i for i, rel in enumerate(self.sup_relations)}
        self.decoder = EdgeDecoder(hidden_dim, num_relations=len(self.sup_relations))
        self.hidden_dim = hidden_dim

    # ------------------------------------------------------------------ #
    def encode(self, data) -> Dict[str, torch.Tensor]:
        return self.encoder(data.x_dict, data.edge_index_dict)

    def decode_relation(self, h_dict: Dict[str, torch.Tensor], data,
                        rel: Relation) -> torch.Tensor:
        src_kind, _, dst_kind = rel
        edge_index = data[rel].edge_index
        if edge_index.numel() == 0:
            return torch.zeros((0,), device=next(self.parameters()).device)
        h_src = h_dict[src_kind][edge_index[0]]
        h_dst = h_dict[dst_kind][edge_index[1]]
        return self.decoder(h_src, h_dst, self.rel_to_id[rel])

    def forward(self, data) -> Dict[Relation, torch.Tensor]:
        """Return {relation: edge logits} for every supervised relation."""
        h_dict = self.encode(data)
        return {rel: self.decode_relation(h_dict, data, rel)
                for rel in self.sup_relations}

    @torch.no_grad()
    def predict_scores(self, data) -> Dict[Relation, torch.Tensor]:
        """Return {relation: sigmoid risk scores} in eval mode."""
        self.eval()
        return {rel: torch.sigmoid(logits) for rel, logits in self.forward(data).items()}


def build_model(hidden_dim: int = 128, num_layers: int = 3, heads: int = 4,
                dropout: float = 0.3) -> CloudGraphSecGNN:
    return CloudGraphSecGNN(hidden_dim, num_layers, heads, dropout)
