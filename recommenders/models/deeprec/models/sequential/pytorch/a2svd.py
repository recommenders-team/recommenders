# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.

"""PyTorch implementation of A2SVD for sequential recommendation."""

from __future__ import annotations

import torch

from recommenders.models.deeprec.models.sequential.pytorch.sequential_base import (
    Attention,
    SequentialBaseModel,
)

__all__ = ["A2SVDModel"]


class A2SVDModel(SequentialBaseModel):
    """Summarize a user's history with attention and score a candidate item.

    A learned query assigns a weight to each item and category pair in the
    history. The prediction network receives the weighted sum of these pairs
    followed by the candidate's item and category embeddings.

    :Citation:

        Z. Yu, J. Lian, A. Mahmoody, G. Liu and X. Xie, "Adaptive User Modeling
        with Long and Short-Term Preferences for Personalized Recommendation",
        IJCAI, 2019, pp. 4213-4219.
    """

    def __init__(
        self,
        user_vocab: str,
        item_vocab: str,
        cate_vocab: str,
        max_seq_length: int = 50,
        min_seq_length: int = 1,
        item_embedding_dim: int = 32,
        cate_embedding_dim: int = 8,
        user_embedding_dim: int = 16,
        attention_size: int | None = None,
        layer_sizes: list[int] | None = None,
        activation: list[str] | None = None,
        dropout: list[float] | None = None,
        user_dropout: bool = True,
        enable_BN: bool = True,
        init_method: str = "tnormal",
        init_value: float = 0.01,
        seed: int | None = None,
    ) -> None:
        """Build the history encoder and prediction network.

        Args:
            user_vocab, item_vocab, cate_vocab (str): Paths to vocabulary pickles.
            max_seq_length (int): History length after padding or truncation.
            min_seq_length (int): Minimum history length to include.
            item_embedding_dim, cate_embedding_dim, user_embedding_dim (int):
                Embedding sizes.
            attention_size (int): Query width. Must equal the sum of the item
                and category embedding sizes. Both None and 0 infer that width.
            layer_sizes (list[int]): Hidden layer sizes of the prediction network.
            activation (list[str]): Activation for each hidden layer.
            dropout (list[float]): Dropout rate for each hidden layer.
            user_dropout (bool): Apply dropout in the prediction network.
            enable_BN (bool): Use batch normalization in the prediction network.
            init_method (str): Weight initialization method.
            init_value (float): Scale for weight initialization.
            seed (int): Random seed.
        """
        embedding_dim = item_embedding_dim + cate_embedding_dim
        if attention_size not in (None, 0, embedding_dim):
            raise ValueError(
                "A2SVD requires attention_size == item_embedding_dim + "
                f"cate_embedding_dim, got {attention_size} != {embedding_dim}."
            )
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
        self.attention_size = embedding_dim
        self._finalize()

    def _build_seq_graph(self) -> int:
        self.asvd_attention = Attention(
            self.attention_size, self.attention_size, self.init_method, self.init_value
        )
        return 2 * self.attention_size

    def _seq_forward(self, batch: dict) -> torch.Tensor:
        history = torch.cat(
            [self.item_history_embedding, self.cate_history_embedding], dim=-1
        )
        # The original A2SVD includes the learned padding row in the softmax.
        pooled = self.asvd_attention(history).sum(dim=1)
        return torch.cat([pooled, self.target_item_embedding], dim=-1)
