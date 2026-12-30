# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.

"""PyTorch port of SUM (Sequential User Matrix).

Reproduces ``_build_seq_graph`` from the TF-1.x ``SUMModel`` in
``recommenders/models/deeprec/models/sequential/sum.py`` and the ``SUMCell`` and
``SUMV2Cell`` of ``sum_cells.py`` as a standalone ``nn.Module`` built on
:class:`SequentialBaseModel`. A user is represented by several memory channels instead of
one vector. The history is written into the channels item by item, and the target item
decides how much each channel counts for the prediction.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from recommenders.models.deeprec.models.sequential.pytorch.sequential_base import (
    SequentialBaseModel,
    init_weight_,
)

__all__ = ["SUMModel"]


class SUMCell(nn.Module):
    """Write a history into the memory channels (TF ``SUMCell``).

    The last channel is the highway channel, which every item is written to. The other
    channels share an item according to attention weights.
    """

    def __init__(self, input_dim: int, hidden_size: int, slots: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.slots = slots
        self.heads = nn.Parameter(torch.empty(slots - 1, input_dim))
        self.reset = nn.Linear(input_dim + hidden_size, 1)
        self.erase = nn.Linear(input_dim + hidden_size, hidden_size)
        self.add = nn.Linear(input_dim + hidden_size, hidden_size)
        self.alpha = nn.Parameter(torch.tensor(0.98))
        self.beta = nn.Parameter(torch.tensor(1.02))
        nn.init.xavier_uniform_(self.heads)
        for layer in (self.reset, self.erase, self.add):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.ones_(layer.bias)

    def _writing_attention(
        self, reading_attention: torch.Tensor, inputs: torch.Tensor
    ) -> torch.Tensor:
        """Weights ``[B, S - 1]`` for writing an item to the channels."""
        return reading_attention

    def forward(self, inputs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """inputs ``[B, T, E]``, lengths ``[B]`` -> memory channels ``[B, S, H]``."""
        attention = torch.softmax(self.beta * (inputs @ self.heads.T), dim=-1)

        # An item counts differently when it is similar to the one before it. The first
        # item has no predecessor, which is the same as a similarity of zero.
        # TF limits the squared norm to 1e-12, so the norm to 1e-6.
        unit = F.normalize(inputs, dim=-1, eps=1e-6)
        similarity = F.pad((unit[:, 1:] * unit[:, :-1]).sum(dim=-1), (1, 0))
        decay = torch.pow(self.alpha, similarity)

        memory = inputs.new_zeros(len(inputs), self.slots, self.hidden_size)
        for t in range(int(lengths.max())):
            x = inputs[:, t]
            channels = (memory[:, :-1] * attention[:, t].unsqueeze(-1)).sum(dim=1)
            summary = (channels + memory[:, -1]) / 2
            x_summary = torch.cat([x, summary], dim=-1)
            reset = torch.sigmoid(self.reset(x_summary))
            erase = torch.sigmoid(self.erase(x_summary))
            add = torch.tanh(self.add(torch.cat([x, reset * summary], dim=-1)))

            weights = self._writing_attention(attention[:, t], x_summary)
            weights = F.pad(weights, (0, 1), value=1.0) * decay[:, t].unsqueeze(-1)
            weights = weights.unsqueeze(-1) * erase.unsqueeze(1)
            updated = memory * (1 - weights) + weights * add.unsqueeze(1)
            # A history that has ended keeps its memory
            memory = torch.where((t < lengths)[:, None, None], updated, memory)
        return memory


class SUMV2Cell(SUMCell):
    """SUM cell with its own attention for writing (TF ``SUMV2Cell``)."""

    def __init__(self, input_dim: int, hidden_size: int, slots: int) -> None:
        super().__init__(input_dim, hidden_size, slots)
        self.writing_in = nn.Linear(input_dim + hidden_size, hidden_size)
        self.writing_out = nn.Linear(hidden_size, slots - 1, bias=False)
        nn.init.xavier_uniform_(self.writing_in.weight)
        nn.init.ones_(self.writing_in.bias)
        nn.init.xavier_uniform_(self.writing_out.weight)

    def _writing_attention(
        self, reading_attention: torch.Tensor, inputs: torch.Tensor
    ) -> torch.Tensor:
        hidden = torch.relu(self.writing_in(inputs))
        return torch.softmax(self.writing_out(hidden), dim=-1)


_CELLS = {"SUM": SUMCell, "SUMV2": SUMV2Cell}


class SUMModel(SequentialBaseModel):
    """Sequential User Matrix model (PyTorch).

    :Citation:

        J. Lian, I. Batal, Z. Liu, A. Soni, E. Y. Kang, Y. Wang and X. Xie,
        "Multi-Interest-Aware User Modeling for Large-Scale Sequential Recommendations",
        arXiv preprint arXiv:2102.09211, 2021.
    """

    unregularized_params = ("cell.alpha", "cell.beta")

    def __init__(
        self,
        user_vocab: str,
        item_vocab: str,
        cate_vocab: str,
        max_seq_length: int = 50,
        item_embedding_dim: int = 32,
        cate_embedding_dim: int = 8,
        user_embedding_dim: int = 16,
        hidden_size: int = 40,
        slots: int = 4,
        cell: str = "SUM",
        layer_sizes: list[int] | None = None,
        activation: list[str] | None = None,
        dropout: list[float] | None = None,
        user_dropout: bool = True,
        enable_BN: bool = True,
        init_method: str = "tnormal",
        init_value: float = 0.01,
        seed: int | None = None,
    ) -> None:
        """Build the PyTorch SUM model.

        Architecture arguments live on the constructor; training-time knobs
        (epochs, learning rate, batch size, regularization, ...) belong on
        :meth:`fit`. The user/item/category vocabulary pickles size the embedding
        tables and are also used by the internal data loader.

        Args:
            user_vocab, item_vocab, cate_vocab (str): Paths to the vocabulary pickles.
            max_seq_length (int): Maximum history length.
            item_embedding_dim, cate_embedding_dim, user_embedding_dim (int): Embedding
                sizes.
            hidden_size (int): Size of a memory channel.
            slots (int): Number of memory channels, including the highway channel.
            cell (str): ``SUM``, or ``SUMV2`` for a cell with its own attention for
                writing to the channels.
            layer_sizes (list[int]): Final prediction MLP layer sizes.
            activation (list[str]): Per-layer activations for the MLP head.
            dropout (list[float]): Per-layer dropout rates. Defaults to no dropout.
            user_dropout (bool): Whether to apply dropout in the MLP head.
            enable_BN (bool): Whether to use batch normalization in the MLP head.
            init_method (str): Weight init scheme (``tnormal`` by default). It applies
                to the embeddings, the attention of the target item and the MLP head;
                the cell uses Glorot-uniform weights as in the TF implementation.
            init_value (float): Std/scale for weight initialization.
            seed (int): Random seed.
        """
        if cell not in _CELLS:
            raise ValueError(f"cell must be one of {list(_CELLS)}, got {cell!r}.")
        if slots < 2:
            raise ValueError(f"SUM requires at least 2 slots, got {slots}.")
        self.hidden_size = hidden_size
        self.slots = slots
        self.cell_type = cell
        super().__init__(
            user_vocab=user_vocab,
            item_vocab=item_vocab,
            cate_vocab=cate_vocab,
            max_seq_length=max_seq_length,
            item_embedding_dim=item_embedding_dim,
            cate_embedding_dim=cate_embedding_dim,
            user_embedding_dim=user_embedding_dim,
            layer_sizes=layer_sizes,
            activation=activation,
            dropout=dropout if dropout is not None else [0.0, 0.0],
            user_dropout=user_dropout,
            enable_BN=enable_BN,
            init_method=init_method,
            init_value=init_value,
            seed=seed,
        )
        self._finalize()

    def _build_seq_graph(self) -> int:
        e = self.item_embedding_dim + self.cate_embedding_dim
        self.cell = _CELLS[self.cell_type](e, self.hidden_size, self.slots)
        self.query_attention = nn.Parameter(torch.empty(self.hidden_size, e))
        init_weight_(self.query_attention, self.init_method, self.init_value)
        return self.hidden_size + e

    def _seq_forward(self, batch: dict) -> torch.Tensor:
        """Return the user vector and the target item ``[B, H + E]``."""
        memory = self.cell(
            torch.cat(
                [self.item_history_embedding, self.cate_history_embedding], dim=-1
            ),
            batch["mask"].sum(dim=1),
        )
        target = self.target_item_embedding
        scores = torch.einsum("bsh,he,be->bs", memory, self.query_attention, target)
        attention = torch.softmax(scores, dim=-1)
        user = (memory * attention.unsqueeze(-1)).sum(dim=1)
        return torch.cat([user, target], dim=-1)
