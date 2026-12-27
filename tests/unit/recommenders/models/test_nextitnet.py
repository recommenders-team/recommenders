# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.

import os
import pickle

import numpy as np
import pytest

from recommenders.models.deeprec.io.nextitnet_dataset import NextItNetDataset
from recommenders.models.deeprec.io.sequential_dataset import SequentialDataset

try:
    import torch

    from recommenders.models.deeprec.models.sequential.pytorch.nextitnet import (
        NextItNetModel,
        ResidualBlock,
    )
except ImportError:
    pass  # skip if torch is not installed

N_ITEMS = 30
N_CATES = 5
MAX_SEQ_LENGTH = 8


def _cate(item):
    return 1 + item % N_CATES


def _line(label, history, target):
    times = range(1300000000, 1300000000 + 86400 * (len(history) + 1), 86400)
    return "\t".join(
        [
            str(label),
            "U1",
            f"I{target}",
            f"C{_cate(target)}",
            str(times[-1]),
            ",".join(f"I{item}" for item in history),
            ",".join(f"C{_cate(item)}" for item in history),
            ",".join(str(time) for time in times[:-1]),
        ]
    )


@pytest.fixture(scope="module")
def synthetic_nextitnet(tmp_path_factory):
    """Tiny synthetic vocabs + train/valid/test files (no Amazon download).

    Item ``i`` is always followed by item ``i + 1``, so that the next item can be learned.
    """
    d = tmp_path_factory.mktemp("nextitnet_pt")
    paths = {"dir": str(d)}
    # index 0 is reserved for OOV/PAD
    for name, prefix, size in [
        ("user_vocab", "U", 2),
        ("item_vocab", "I", N_ITEMS + 1),
        ("cate_vocab", "C", N_CATES + 1),
    ]:
        paths[name] = os.path.join(d, f"{name}.pkl")
        with open(paths[name], "wb") as f:
            pickle.dump({f"{prefix}{i}": i for i in range(size)}, f)

    rng = np.random.RandomState(0)

    def sequence():
        length = rng.randint(3, 13)
        items = (rng.randint(N_ITEMS) + np.arange(length + 1)) % N_ITEMS + 1
        return items[:-1].tolist(), int(items[-1])

    # train: positives only (the negatives are sampled in-batch)
    with open(os.path.join(d, "train_data"), "w") as f:
        for _ in range(200):
            f.write(_line(1, *sequence()) + "\n")

    # valid/test: groups of (1 pos + 4 neg) consecutive lines
    for name in ["valid_data", "test_data"]:
        with open(os.path.join(d, name), "w") as f:
            for _ in range(20):
                history, target = sequence()
                f.write(_line(1, history, target) + "\n")
                others = [i for i in range(1, N_ITEMS + 1) if i != target]
                for negative in rng.choice(others, 4, replace=False):
                    f.write(_line(0, history, negative) + "\n")
    return paths


def _build_dataset(paths, cls=NextItNetDataset):
    return cls(
        paths["user_vocab"], paths["item_vocab"], paths["cate_vocab"], MAX_SEQ_LENGTH
    )


def _build_model(paths, **overrides):
    kwargs = dict(
        user_vocab=paths["user_vocab"],
        item_vocab=paths["item_vocab"],
        cate_vocab=paths["cate_vocab"],
        max_seq_length=MAX_SEQ_LENGTH,
        item_embedding_dim=12,
        cate_embedding_dim=4,
        dilations=[1, 2],
        kernel_size=3,
        layer_sizes=[16, 8],
        activation=["relu", "relu"],
        dropout=[0.0, 0.0],
        seed=42,
    )
    kwargs.update(overrides)
    return NextItNetModel(**kwargs)


def _load(paths, dataset, filename, batch_num_ngs):
    return next(
        dataset.load_data_from_file(
            os.path.join(paths["dir"], filename),
            batch_size=100,
            batch_num_ngs=batch_num_ngs,
        )
    )


# --------------------------- NextItNetDataset ---------------------------


def test_dataset_aligns_histories_to_the_right(synthetic_nextitnet):
    batch = _load(
        synthetic_nextitnet, _build_dataset(synthetic_nextitnet), "test_data", 0
    )
    expected = _load(
        synthetic_nextitnet,
        _build_dataset(synthetic_nextitnet, SequentialDataset),
        "test_data",
        0,
    )

    lengths = expected["mask"].sum(axis=1).astype(int)
    assert lengths.min() < MAX_SEQ_LENGTH  # there is padding to move
    for key in expected:
        if expected[key].shape != expected["mask"].shape:
            np.testing.assert_array_equal(batch[key], expected[key])
            continue
        for row, expected_row, length in zip(batch[key], expected[key], lengths):
            np.testing.assert_array_equal(row[-length:], expected_row[:length])
            assert not row[:-length].any()


def test_dataset_targets_are_the_next_items(synthetic_nextitnet):
    dataset = _build_dataset(synthetic_nextitnet)
    batch = _load(synthetic_nextitnet, dataset, "train_data", 4)

    history, items = batch["item_history"], batch["items"]
    assert history.shape == (100, MAX_SEQ_LENGTH)
    assert items.shape == (100, MAX_SEQ_LENGTH, 5)
    np.testing.assert_array_equal(items[:, :-1, 0], history[:, 1:])
    np.testing.assert_array_equal(items[:, -1, 0], history[:, -1] % N_ITEMS + 1)
    np.testing.assert_array_equal(batch["labels"][..., 0], 1)
    assert not batch["labels"][..., 1:].any()
    # every item, positive or negative, comes with its own category
    np.testing.assert_array_equal(
        batch["cates"], np.where(items > 0, 1 + items % N_CATES, 0)
    )


def test_dataset_negatives_are_other_targets_of_the_batch(synthetic_nextitnet):
    dataset = _build_dataset(synthetic_nextitnet)
    items = _load(synthetic_nextitnet, dataset, "train_data", 4)["items"]

    assert (items[..., 1:] != items[..., :1]).all()
    assert set(items[..., 1:].ravel()) == set(items[:, -1, 0])


def test_dataset_draws_negatives_uniformly_from_the_instances(synthetic_nextitnet):
    dataset = _build_dataset(synthetic_nextitnet)
    history, times = [9, 1], [0.0, 0.0]
    targets = [1, 2, 2, 2, 3, 4]
    np.random.seed(0)
    batch = dataset._convert_data(
        *([1] * 6, [1] * 6, targets, [1] * 6, [history] * 6, [[1, 1]] * 6),
        *([0.0] * 6, [times] * 6, [times] * 6, [times] * 6),
        batch_num_ngs=5000,
    )

    # The positive before the last position is item 1, which is left out
    drawn, counts = np.unique(batch["items"][:, -2, 1:], return_counts=True)
    np.testing.assert_array_equal(drawn, [2, 3, 4])
    np.testing.assert_allclose(counts / counts.sum(), [0.6, 0.2, 0.2], atol=0.02)
    # The positive at the last position is item 2 for the second instance
    drawn, counts = np.unique(batch["items"][1, -1, 1:], return_counts=True)
    np.testing.assert_array_equal(drawn, [1, 3, 4])
    np.testing.assert_allclose(counts / counts.sum(), [1 / 3] * 3, atol=0.05)


@pytest.mark.parametrize("targets", [[1, 2, 3, 4], [7, 7, 7, 7, 7]])
def test_dataset_with_too_little_data_for_negatives(
    synthetic_nextitnet, tmp_path, targets
):
    train_file = tmp_path / "train_data"
    train_file.write_text("\n".join(_line(1, [5, 6], target) for target in targets))
    batches = _build_dataset(synthetic_nextitnet).load_data_from_file(
        str(train_file), batch_size=5, batch_num_ngs=4
    )

    if len(targets) < 5:
        assert list(batches) == [None]
    else:
        with pytest.raises(ValueError, match="two distinct target items"):
            next(batches)


# --------------------------- ResidualBlock ---------------------------


@pytest.mark.parametrize("kernel_size, dilation", [(3, 1), (3, 4), (2, 2), (1, 3)])
def test_residual_block_matches_tf_reference(kernel_size, dilation):
    """Compare with the formulas of the TF ``_nextitnet_residual_block_one``."""
    torch.manual_seed(0)
    b, t, c = 2, 9, 6
    block = ResidualBlock(c, kernel_size, dilation)
    for p in block.parameters():
        torch.nn.init.normal_(p)
    x = torch.randn(b, t, c)

    def layer_norm(v, layer):
        mean = v.mean(axis=-1, keepdims=True)
        variance = ((v - mean) ** 2).mean(axis=-1, keepdims=True)
        v = (v - mean) / np.sqrt(variance + 1e-8)
        return layer.weight.detach().numpy() * v + layer.bias.detach().numpy()

    def linear(v, layer):
        return v @ layer.weight.detach().numpy().T + layer.bias.detach().numpy()

    def relu(v):
        return np.maximum(v, 0)

    inputs = x.numpy()
    h = linear(relu(layer_norm(inputs, block.norm_in)), block.conv_in)
    h = relu(layer_norm(h, block.norm_dilated))
    kernel = block.conv_dilated.weight.detach().numpy()  # [out, in, k]
    convolved = np.tile(block.conv_dilated.bias.detach().numpy(), (b, t, 1))
    for position in range(t):
        for k in range(kernel_size):
            source = position - (kernel_size - 1 - k) * dilation
            if source >= 0:  # positions before the start are zero
                convolved[:, position] += h[:, source] @ kernel[:, :, k].T
    h = relu(layer_norm(convolved, block.norm_out))
    expected = inputs + linear(h, block.conv_out)

    out = block(x).detach().numpy()
    assert out.shape == (b, t, c)
    np.testing.assert_allclose(out, expected, atol=1e-4)


def test_residual_block_init_matches_tf():
    torch.manual_seed(0)
    block = ResidualBlock(200, kernel_size=3, dilation=2)
    for layer in [block.conv_in, block.conv_dilated, block.conv_out]:
        assert layer.weight.abs().max().item() <= 0.04
        # A normal distribution with std 0.02 that is cut off at two standard deviations
        assert layer.weight.std().item() == pytest.approx(0.0176, rel=0.02)
        assert torch.count_nonzero(layer.bias) == 0


# --------------------------- Model ---------------------------


def test_nextitnet_does_not_look_ahead(synthetic_nextitnet):
    model = _build_model(synthetic_nextitnet, dilations=[1, 2, 4]).eval()
    x = torch.randn(1, MAX_SEQ_LENGTH, 16, device=model.device)
    changed = x.clone()
    changed[:, 5] += 1
    with torch.no_grad():
        difference = (model.blocks(x) - model.blocks(changed)).abs().sum(dim=-1)[0]
    assert (difference[:5] == 0).all()
    assert (difference[5:] > 0).all()


def test_nextitnet_dilations_and_kernel_size(synthetic_nextitnet):
    model = _build_model(synthetic_nextitnet, dilations=[1, 2, 4], kernel_size=2)
    convs = [block.conv_dilated for block in model.blocks]
    assert [conv.dilation for conv in convs] == [(1,), (2,), (4,)]
    assert all(conv.kernel_size == (2,) for conv in convs)
    default = _build_model(synthetic_nextitnet, dilations=None)
    assert [block.conv_dilated.dilation[0] for block in default.blocks] == [
        *(1, 2, 4),
        *(1, 2, 4),
    ]


def test_nextitnet_forward_shapes(synthetic_nextitnet):
    model = _build_model(synthetic_nextitnet)
    # The output and the target embedding, each with the item and the category
    assert model.logit_fcn.linears[0].in_features == 2 * (12 + 4)
    for filename, num_ngs, rows in [
        ("test_data", 0, 100),
        ("train_data", 4, 100 * MAX_SEQ_LENGTH * 5),
    ]:
        batch = _load(synthetic_nextitnet, model.iterator, filename, num_ngs)
        logit = model(model._to_tensors(batch))
        assert logit.shape == (rows, 1)
        assert torch.isfinite(logit).all()


def test_nextitnet_prediction_matches_the_last_position(synthetic_nextitnet):
    model = _build_model(synthetic_nextitnet).eval()
    batch = model._to_tensors(
        _load(synthetic_nextitnet, model.iterator, "train_data", 4)
    )
    with torch.no_grad():
        logits = model(batch).view(100, MAX_SEQ_LENGTH, 5)
        for i in range(5):
            items, cates = batch["items"][:, -1, i], batch["cates"][:, -1, i]
            predicted = model({**batch, "items": items, "cates": cates})
            assert torch.allclose(predicted[:, 0], logits[:, -1, i], atol=1e-5)


def test_nextitnet_fit_eval_and_load_model(synthetic_nextitnet, tmp_path):
    model = _build_model(synthetic_nextitnet)
    d = synthetic_nextitnet["dir"]
    test_file = os.path.join(d, "test_data")
    model.fit(
        os.path.join(d, "train_data"),
        os.path.join(d, "valid_data"),
        epochs=15,
        batch_size=20,
        learning_rate=0.01,
        train_num_ngs=4,
        valid_num_ngs=4,
        embed_l2=1e-5,
        layer_l2=1e-5,
        save_model=True,
        model_dir=str(tmp_path),
        early_stop=0,
    )
    # The next item follows from the last one, so the model has to find it
    assert model.run_eval(test_file, num_ngs=4)["group_auc"] > 0.95

    # the best checkpoint can be restored into a fresh model
    best = [_build_model(synthetic_nextitnet, seed=s) for s in (0, 1)]
    results = [m.load_model(str(tmp_path)).run_eval(test_file, num_ngs=4) for m in best]
    assert results[0] == results[1]

    out_file = str(tmp_path / "pred.txt")
    model.predict(test_file, out_file, batch_size=100)
    with open(out_file) as f:
        assert len(f.read().split()) == 20 * 5
