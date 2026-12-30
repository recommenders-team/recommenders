# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.

"""PyTorch data loader for NextItNet.

Port of ``recommenders.models.deeprec.io.nextitnet_iterator.NextItNetIterator``. The file
format, the evaluation batches and the ``< 5`` instances -> skip rule are those of
:class:`SequentialDataset`. There are two differences, both kept from the TF iterator:

* Histories are aligned to the right, so the last position always holds the most recent
  item.
* In training, every position has a target: the item that comes next in the history, or
  the target item of the instance for the last position. Each target gets its own
  negatives.

The TF iterator repeats every history once per target and the model drops the copies
again. Here a history appears once, and the targets of a batch have the shape
``[batch, max_seq_length, 1 + batch_num_ngs]`` with the positive item first.
"""

from __future__ import annotations

import numpy as np

from recommenders.models.deeprec.io.sequential_dataset import SequentialDataset

__all__ = ["NextItNetDataset"]

_SEQUENCE_KEYS = (
    "item_history",
    "item_cate_history",
    "mask",
    "time_diff",
    "time_from_first_action",
    "time_to_now",
)


class NextItNetDataset(SequentialDataset):
    """Parse sequential-recommendation files into batches with a target per position."""

    def _convert_data(
        self,
        label_list,
        user_list,
        item_list,
        item_cate_list,
        item_history_batch,
        item_cate_history_batch,
        time_list,
        time_diff_list,
        time_from_first_action_list,
        time_to_now_list,
        batch_num_ngs,
    ):
        """Assemble padded NumPy arrays for one batch.

        Returns ``None`` (skip) when ``batch_num_ngs`` is set and fewer than 5
        instances are available, matching the TF iterator.
        """
        if batch_num_ngs and len(label_list) < 5:
            return None

        # One row per instance. The targets for training are added below.
        res = super()._convert_data(
            label_list,
            user_list,
            item_list,
            item_cate_list,
            item_history_batch,
            item_cate_history_batch,
            time_list,
            time_diff_list,
            time_from_first_action_list,
            time_to_now_list,
            batch_num_ngs=0,
        )

        # Rotating a row by its length moves the padding from the end to the start.
        lengths = res["mask"].sum(axis=1, keepdims=True).astype(np.int64)
        order = (np.arange(self.max_seq_length) + lengths) % self.max_seq_length
        for key in _SEQUENCE_KEYS:
            res[key] = np.take_along_axis(res[key], order, axis=1)

        if batch_num_ngs:
            res["items"], res["cates"], res["labels"] = _next_item_targets(
                res["item_history"],
                res["item_cate_history"],
                res["items"],
                res["cates"],
                batch_num_ngs,
            )
        return res


def _next_item_targets(item_history, cate_history, items, cates, num_ngs):
    """Build the targets of every position, with negatives from the same batch.

    Args:
        item_history, cate_history (np.ndarray): Right-aligned histories ``[B, T]``.
        items, cates (np.ndarray): Target of each instance ``[B]``. The negatives are
            drawn from these.
        num_ngs (int): Negatives per position.

    Returns:
        tuple: Items, categories and labels ``[B, T, 1 + num_ngs]``, positive first.
    """
    positive_items = np.concatenate([item_history[:, 1:], items[:, None]], axis=1)
    positive_cates = np.concatenate([cate_history[:, 1:], cates[:, None]], axis=1)

    # Draw uniformly from the instances with another target item than the positive one.
    # In the order of the target item, the instances to leave out are next to each other.
    by_item = np.argsort(items, kind="stable")
    first = np.searchsorted(items[by_item], positive_items, side="left")
    last = np.searchsorted(items[by_item], positive_items, side="right")
    left_out = last - first
    if (left_out == len(items)).any():
        raise ValueError(
            "Negative sampling needs at least two distinct target items in a batch. "
            "Check that the item vocabulary matches the training file."
        )
    draws = np.random.randint(
        (len(items) - left_out)[:, :, None], size=(*positive_items.shape, num_ngs)
    )
    draws += np.where(draws >= first[:, :, None], left_out[:, :, None], 0)
    negatives = by_item[draws]

    target_items = np.concatenate(
        [positive_items[:, :, None], items[negatives]], axis=2
    )
    target_cates = np.concatenate(
        [positive_cates[:, :, None], cates[negatives]], axis=2
    )
    labels = np.zeros(target_items.shape, dtype=np.float32)
    labels[:, :, 0] = 1.0
    return target_items, target_cates, labels
