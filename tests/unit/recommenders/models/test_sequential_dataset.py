# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.

import pytest

from recommenders.models.deeprec.io.sequential_dataset import SequentialDataset


def test_load_data_from_file_rejects_a_batch_with_one_distinct_item(
    mismatched_vocab_sequences,
):
    files = mismatched_vocab_sequences
    dataset = SequentialDataset(
        files.user_vocab, files.item_vocab, files.cate_vocab, files.max_seq_length
    )
    batches = dataset.load_data_from_file(
        files.data, batch_size=files.batch_size, batch_num_ngs=1
    )

    with pytest.raises(ValueError, match="two distinct items"):
        next(batches)


def test_load_data_from_file_draws_negatives_from_the_file_for_a_one_item_batch(
    skewed_sequences,
):
    files = skewed_sequences
    dataset = SequentialDataset(
        files.user_vocab, files.item_vocab, files.cate_vocab, files.max_seq_length
    )

    batches = list(
        dataset.load_data_from_file(
            files.data, batch_size=files.batch_size, batch_num_ngs=1
        )
    )

    assert len(batches) == 2
    for batch in batches:
        assert (batch["items"][0::2] != batch["items"][1::2]).all()
        assert set(batch["items"]) == {1, 2}
