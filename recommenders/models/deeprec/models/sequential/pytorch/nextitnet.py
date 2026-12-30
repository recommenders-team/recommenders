# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.

"""PyTorch port of NextItNet.

Reproduces ``_build_seq_graph`` from the TF-1.x ``NextItNetModel`` in
``recommenders/models/deeprec/models/sequential/nextitnet.py`` as a standalone
``nn.Module`` built on :class:`SequentialBaseModel`. The item and category embeddings of
the history pass through a stack of residual blocks with dilated causal convolutions, so
the output at a position depends on that position and the ones before it.

In training, the output at *every* position is matched against the item that comes next
(see :class:`NextItNetDataset`). For evaluation and prediction, only the output at the
last position is used.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from recommenders.models.deeprec.io.nextitnet_dataset import NextItNetDataset
from recommenders.models.deeprec.models.sequential.pytorch.sequential_base import (
    SequentialBaseModel,
)

__all__ = ["NextItNetModel"]


class ResidualBlock(nn.Module):
    """Residual block with one dilated causal convolution.

    Mirrors the TF ``_nextitnet_residual_block_one``: a ``1x1`` convolution to half of the
    channels, the dilated convolution and a ``1x1`` convolution back to all channels, each
    after layer normalization and ReLU. The ``1x1`` convolutions are linear layers on the
    channel axis.
    """

    def __init__(self, channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        hidden = channels // 2
        self.padding = (kernel_size - 1) * dilation
        self.norm_in = nn.LayerNorm(channels, eps=1e-8)
        self.conv_in = nn.Linear(channels, hidden)
        self.norm_dilated = nn.LayerNorm(hidden, eps=1e-8)
        self.conv_dilated = nn.Conv1d(hidden, hidden, kernel_size, dilation=dilation)
        self.norm_out = nn.LayerNorm(hidden, eps=1e-8)
        self.conv_out = nn.Linear(hidden, channels)
        for conv in (self.conv_in, self.conv_dilated, self.conv_out):
            # Cut off at two standard deviations, like the TF initializer
            nn.init.trunc_normal_(conv.weight, std=0.02, a=-0.04, b=0.04)
            nn.init.zeros_(conv.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """inputs ``[B, T, C]`` -> ``[B, T, C]``."""
        x = self.conv_in(torch.relu(self.norm_in(inputs)))
        x = torch.relu(self.norm_dilated(x)).transpose(1, 2)  # [B, C / 2, T]
        # Padding only the start keeps later positions out of the output
        x = self.conv_dilated(F.pad(x, (self.padding, 0))).transpose(1, 2)
        return inputs + self.conv_out(torch.relu(self.norm_out(x)))


class NextItNetModel(SequentialBaseModel):
    """NextItNet model (PyTorch).

    :Citation:

        F. Yuan, A. Karatzoglou, I. Arapakis, J. M. Jose and X. He, "A Simple Convolutional
        Generative Network for Next Item Recommendation", in Proceedings of the Twelfth ACM
        International Conference on Web Search and Data Mining, ACM, 2019.

    Note:
        It learns from the order of the items, so it needs data with strong sequences.
    """

    dataset_class = NextItNetDataset

    def __init__(
        self,
        user_vocab: str,
        item_vocab: str,
        cate_vocab: str,
        max_seq_length: int = 50,
        min_seq_length: int = 3,
        item_embedding_dim: int = 32,
        cate_embedding_dim: int = 8,
        user_embedding_dim: int = 16,
        dilations: list[int] | None = None,
        kernel_size: int = 3,
        layer_sizes: list[int] | None = None,
        activation: list[str] | None = None,
        dropout: list[float] | None = None,
        user_dropout: bool = True,
        enable_BN: bool = True,
        init_method: str = "tnormal",
        init_value: float = 0.01,
        seed: int | None = None,
    ) -> None:
        """Build the PyTorch NextItNet model.

        Architecture arguments live on the constructor; training-time knobs
        (epochs, learning rate, batch size, regularization, ...) belong on
        :meth:`fit`. The user/item/category vocabulary pickles size the embedding
        tables and are also used by the internal data loader.

        Args:
            user_vocab, item_vocab, cate_vocab (str): Paths to the vocabulary pickles.
            max_seq_length (int): Maximum history length.
            min_seq_length (int): Minimum history length of an instance to be used.
            item_embedding_dim, cate_embedding_dim, user_embedding_dim (int): Embedding
                sizes. The convolutions have ``item_embedding_dim + cate_embedding_dim``
                channels.
            dilations (list[int]): Dilation of each residual block. Defaults to
                ``[1, 2, 4, 1, 2, 4]``.
            kernel_size (int): Kernel size of the dilated convolutions.
            layer_sizes (list[int]): Final prediction MLP layer sizes.
            activation (list[str]): Per-layer activations for the MLP head.
            dropout (list[float]): Per-layer dropout rates.
            user_dropout (bool): Whether to apply dropout in the MLP head.
            enable_BN (bool): Whether to use batch normalization in the MLP head.
            init_method (str): Weight init scheme (``tnormal`` by default). It applies
                to the embeddings and the MLP head; the convolutions use a truncated
                normal with a standard deviation of 0.02 as in the TF implementation.
            init_value (float): Std/scale for weight initialization.
            seed (int): Random seed.
        """
        self.dilations = dilations if dilations is not None else [1, 2, 4, 1, 2, 4]
        self.kernel_size = kernel_size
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
            dropout=dropout,
            user_dropout=user_dropout,
            enable_BN=enable_BN,
            init_method=init_method,
            init_value=init_value,
            seed=seed,
        )
        self.min_seq_length = min_seq_length
        self._finalize()

    def _build_seq_graph(self) -> int:
        channels = self.item_embedding_dim + self.cate_embedding_dim
        self.blocks = nn.Sequential(
            *(
                ResidualBlock(channels, self.kernel_size, dilation)
                for dilation in self.dilations
            )
        )
        return 2 * channels

    def _seq_forward(self, batch: dict) -> torch.Tensor:
        """Pair the output with the targets.

        Returns ``[B, 2 * C]`` for one target per instance, and
        ``[B * T * (1 + num_ngs), 2 * C]`` for targets at every position.
        """
        output = self.blocks(
            torch.cat(
                [self.item_history_embedding, self.cate_history_embedding], dim=-1
            )
        )
        targets = self.target_item_embedding
        if targets.dim() == 2:
            return torch.cat([output[:, -1], targets], dim=-1)
        output = output.unsqueeze(2).expand(-1, -1, targets.shape[2], -1)
        return torch.cat([output, targets], dim=-1).flatten(end_dim=2)
