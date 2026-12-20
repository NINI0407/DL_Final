"""Entity-embedding MLP for LN(IC50) regression.

Every input is categorical, so there is nothing to standardise and no numeric
branch: each feature gets its own embedding table, the vectors are concatenated,
and an MLP reads the whole thing.

Why embeddings rather than one-hot:

* One-hot gives each of the 969 cell lines an independent weight. An embedding
  gives it a vector, so cell lines that respond alike can end up near each other
  and share statistical strength. That is also what makes the learned space
  worth plotting afterwards.
* Gradient boosting cannot even declare the ID columns as categorical - sklearn
  caps that at 255 levels. The embedding has no such ceiling.
* The Ridge baseline is additive by construction: drug effect + cell-line
  effect. The MLP sees the concatenated vectors together, so it can represent
  "this drug is potent *specifically* against this kind of cell line", which is
  the interaction the whole task hinges on.
"""
import math

import torch
import torch.nn as nn


def embedding_dim(cardinality: int, cap: int = 32) -> int:
    """A standard heuristic: grows with cardinality, saturates at `cap`."""
    return int(min(cap, max(4, round(1.6 * cardinality ** 0.56))))


class DrugResponseNet(nn.Module):
    def __init__(self, cardinalities: dict[str, int],
                 hidden=(256, 128, 64), dropout=0.3, emb_dropout=0.05):
        super().__init__()
        self.feature_names = list(cardinalities)

        self.embeddings = nn.ModuleList([
            nn.Embedding(cardinalities[name], embedding_dim(cardinalities[name]))
            for name in self.feature_names
        ])
        self.emb_dims = [e.embedding_dim for e in self.embeddings]
        self.emb_dropout = nn.Dropout(emb_dropout)

        layers, in_dim = [], sum(self.emb_dims)
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h),
                       nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Embedding):
            # Small uniform init keeps the concatenated vector well-scaled
            # before the first BatchNorm sees it.
            bound = 1.0 / math.sqrt(m.embedding_dim)
            nn.init.uniform_(m.weight, -bound, bound)
        elif isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, n_features) of int64 codes -> (batch,) predictions."""
        vectors = [emb(x[:, i]) for i, emb in enumerate(self.embeddings)]
        z = self.emb_dropout(torch.cat(vectors, dim=1))
        return self.mlp(z).squeeze(-1)

    def embedding_table(self, feature: str) -> torch.Tensor:
        """The learned vectors for one feature - used for the t-SNE figure."""
        return self.embeddings[self.feature_names.index(feature)].weight.detach()

    def describe(self) -> str:
        rows = [f"  {n:<22} {c:>5} values -> dim {d}"
                for n, c, d in zip(self.feature_names,
                                   [e.num_embeddings for e in self.embeddings],
                                   self.emb_dims)]
        n_params = sum(p.numel() for p in self.parameters())
        return ("DrugResponseNet\n" + "\n".join(rows) +
                f"\n  concatenated input dim: {sum(self.emb_dims)}"
                f"\n  trainable parameters  : {n_params:,}")
