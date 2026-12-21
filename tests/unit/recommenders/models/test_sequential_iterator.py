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
