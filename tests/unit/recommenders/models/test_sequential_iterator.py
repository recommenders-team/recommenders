# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.

import pytest

try:
    import tensorflow as tf

    from recommenders.models.deeprec.io.sequential_iterator import SequentialIterator
except ImportError:
    pass  # skip if tensorflow is not installed


@pytest.mark.gpu
def test_load_data_from_file_rejects_a_batch_with_one_distinct_item(
    mismatched_vocab_sequences,
):
    iterator = SequentialIterator(mismatched_vocab_sequences, tf.Graph())
    batches = iterator.load_data_from_file(
        mismatched_vocab_sequences.data, batch_num_ngs=1
    )

    with pytest.raises(ValueError, match="two distinct items"):
        next(batches)


@pytest.mark.gpu
def test_load_data_from_file_draws_negatives_from_the_file_for_a_one_item_batch(
    skewed_sequences,
):
    iterator = SequentialIterator(skewed_sequences, tf.Graph())

    batches = list(iterator.load_data_from_file(skewed_sequences.data, batch_num_ngs=1))

    assert len(batches) == 2
    for batch in batches:
        items = batch[iterator.items]
        assert (items[0::2] != items[1::2]).all()
