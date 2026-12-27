# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.

import os
import pickle

import numpy as np
import pytest

try:
    import torch

    from recommenders.models.deeprec.models.sequential.pytorch.sum import (
        SUMCell,
        SUMModel,
        SUMV2Cell,
    )
except ImportError:
    pass  # skip if torch is not installed

N_ITEMS = 30
N_CATES = 5


def _line(label, history, target):
    times = range(1300000000, 1300000000 + 86400 * (len(history) + 1), 86400)
    return "\t".join(
        [
            str(label),
            "U1",
            f"I{target}",
            f"C{1 + target % N_CATES}",
            str(times[-1]),
            ",".join(f"I{item}" for item in history),
            ",".join(f"C{1 + item % N_CATES}" for item in history),
            ",".join(str(time) for time in times[:-1]),
        ]
    )


@pytest.fixture(scope="module")
def synthetic_sum(tmp_path_factory):
    """Tiny synthetic vocabs + train/valid/test files (no Amazon download).

    A history has items from two of the five categories, in random order, and so does
    the target item. The model has to keep both interests of a user apart.
    """
    d = tmp_path_factory.mktemp("sum_pt")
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
    all_items = np.arange(1, N_ITEMS + 1)

    def sequence():
        interests = rng.choice(N_CATES, 2, replace=False)
        liked = np.isin(all_items % N_CATES, interests)
        history = rng.choice(all_items[liked], rng.randint(4, 10)).tolist()
        return history, all_items[liked], all_items[~liked]

    # train: positives only (the negatives are sampled in-batch)
    with open(os.path.join(d, "train_data"), "w") as f:
        for _ in range(1000):
            history, liked, _ = sequence()
            f.write(_line(1, history, rng.choice(liked)) + "\n")

    # valid/test: groups of (1 pos + 4 neg) consecutive lines
    for name in ["valid_data", "test_data"]:
        with open(os.path.join(d, name), "w") as f:
            for _ in range(20):
                history, liked, others = sequence()
                f.write(_line(1, history, rng.choice(liked)) + "\n")
                for negative in rng.choice(others, 4, replace=False):
                    f.write(_line(0, history, negative) + "\n")
    return paths


def _build_model(paths, **overrides):
    kwargs = dict(
        user_vocab=paths["user_vocab"],
        item_vocab=paths["item_vocab"],
        cate_vocab=paths["cate_vocab"],
        max_seq_length=10,
        item_embedding_dim=12,
        cate_embedding_dim=4,
        hidden_size=8,
        slots=3,
        layer_sizes=[16, 8],
        activation=["relu", "relu"],
        seed=42,
    )
    kwargs.update(overrides)
    return SUMModel(**kwargs)


def _first_batch(paths, model, filename="test_data", batch_num_ngs=0):
    np_batch = next(
        model.iterator.load_data_from_file(
            os.path.join(paths["dir"], filename),
            batch_size=100,
            batch_num_ngs=batch_num_ngs,
        )
    )
    return model._to_tensors(np_batch)


# --------------------------- Cells ---------------------------


def _tf_reference(cell, inputs, lengths):
    """The formulas of ``call`` in the TF cells, one history and step at a time."""
    p = {name: value.detach().numpy() for name, value in cell.named_parameters()}

    def softmax(x):
        x = np.exp(x - x.max())
        return x / x.sum()

    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    def linear(name, x):
        return p[f"{name}.weight"] @ x + p[f"{name}.bias"]

    def l2_normalize(x):
        return x / np.sqrt(max((x**2).sum(), 1e-12))

    outputs = np.zeros((len(inputs), cell.slots, cell.hidden_size))
    for state, history, length in zip(outputs, inputs, lengths):
        last = np.zeros(inputs.shape[-1])
        for x in history[:length]:
            att_weights = softmax(p["beta"] * p["heads"] @ x)
            h_hat = (att_weights @ state[:-1] + state[-1]) / 2
            x_h = np.concatenate([x, h_hat])
            if isinstance(cell, SUMV2Cell):
                hidden = np.maximum(linear("writing_in", x_h), 0)
                att_weights = softmax(p["writing_out.weight"] @ hidden)
            dist = p["alpha"] ** (l2_normalize(last) @ l2_normalize(x))
            reset = sigmoid(linear("reset", x_h))
            erase = sigmoid(linear("erase", x_h))
            add = np.tanh(linear("add", np.concatenate([x, reset * h_hat])))
            for slot, weight in enumerate([*(att_weights * dist), dist]):
                state[slot] = state[slot] * (1 - weight * erase) + weight * erase * add
            last = x
    return outputs


@pytest.mark.parametrize("cell_class", ["SUMCell", "SUMV2Cell"])
@pytest.mark.parametrize("slots", [2, 5])
def test_cell_matches_tf_reference(cell_class, slots):
    torch.manual_seed(0)
    cell = {"SUMCell": SUMCell, "SUMV2Cell": SUMV2Cell}[cell_class](6, 4, slots)
    for name, p in cell.named_parameters():
        # alpha is the base of a power
        torch.nn.init.constant_(p, 0.6) if name == "alpha" else torch.nn.init.normal_(p)
    inputs = torch.randn(4, 7, 6)
    inputs[1, 3] = 0  # an item without a direction
    lengths = torch.tensor([7, 5, 1, 0])

    out = cell(inputs, lengths).detach().numpy()
    assert out.shape == (4, slots, 4)
    expected = _tf_reference(cell, inputs.numpy(), lengths.tolist())
    np.testing.assert_allclose(out, expected, atol=1e-5)


def test_cell_ignores_padding():
    torch.manual_seed(0)
    cell = SUMCell(6, 4, slots=3)
    inputs = torch.randn(2, 5, 6)
    lengths = torch.tensor([3, 5])
    padded = torch.cat([inputs, torch.randn(2, 4, 6)], dim=1)
    padded[0, 3:] = 100
    assert torch.equal(cell(inputs, lengths), cell(padded, lengths))


def test_cell_init_matches_tf():
    torch.manual_seed(0)
    cell = SUMV2Cell(200, 100, slots=6)
    assert cell.alpha.item() == pytest.approx(0.98)
    assert cell.beta.item() == pytest.approx(1.02)
    for name, p in cell.named_parameters():
        if name.endswith("bias"):
            assert torch.all(p == 1)
        elif p.dim() == 2:  # Glorot uniform
            limit = np.sqrt(6 / sum(p.shape))
            assert 0.95 * limit < p.abs().max().item() <= limit


# --------------------------- Model ---------------------------


@pytest.mark.parametrize("cell", ["SUM", "SUMV2"])
def test_sum_forward(synthetic_sum, cell):
    model = _build_model(synthetic_sum, cell=cell)
    assert isinstance(model.cell, {"SUM": SUMCell, "SUMV2": SUMV2Cell}[cell])
    # The user vector and the target embedding with item and category
    assert model.logit_fcn.linears[0].in_features == 8 + 12 + 4

    logit = model(_first_batch(synthetic_sum, model))
    assert logit.shape == (100, 1)
    logit.sum().backward()
    unused = [name for name, p in model.named_parameters() if p.grad is None]
    assert unused == ["user_lookup.weight"]
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )


def test_sum_reads_the_channels_with_the_target_item(synthetic_sum):
    model = _build_model(synthetic_sum).eval()
    batch = _first_batch(synthetic_sum, model)
    model._lookup(batch)
    # With one-hot channels, the user vector is the attention of the target item
    memory = torch.eye(3, 8, device=model.device).expand(100, 3, 8)
    model.cell.forward = lambda inputs, lengths: memory
    with torch.no_grad():
        output = model._seq_forward(batch)
        scores = model.target_item_embedding @ model.query_attention[:3].T
    assert torch.allclose(output[:, :3], torch.softmax(scores, dim=1))
    assert torch.equal(output[:, 8:], model.target_item_embedding)


def test_sum_regularization_leaves_out_alpha_and_beta(synthetic_sum):
    model = _build_model(synthetic_sum)
    batch = _first_batch(synthetic_sum, model)
    model.embed_l2 = model.embed_l1 = model.layer_l1 = 0
    model.layer_l2 = 0.1
    model._regular_loss(batch).backward()
    assert model.cell.alpha.grad is None
    assert model.cell.beta.grad is None
    torch.testing.assert_close(model.cell.heads.grad, 0.1 * model.cell.heads.detach())


@pytest.mark.parametrize("overrides", [{"cell": "GRU"}, {"slots": 1}])
def test_sum_rejects_invalid_arguments(synthetic_sum, overrides):
    with pytest.raises(ValueError, match=next(iter(overrides))):
        _build_model(synthetic_sum, **overrides)


@pytest.mark.parametrize("cell", ["SUM", "SUMV2"])
def test_sum_fit_eval_and_load_model(synthetic_sum, tmp_path, cell):
    model = _build_model(synthetic_sum, cell=cell, init_value=0.1)
    d = synthetic_sum["dir"]
    test_file = os.path.join(d, "test_data")
    model.fit(
        os.path.join(d, "train_data"),
        os.path.join(d, "valid_data"),
        epochs=10,
        batch_size=50,
        learning_rate=0.01,
        train_num_ngs=4,
        valid_num_ngs=4,
        embed_l2=1e-5,
        layer_l2=1e-5,
        save_model=True,
        model_dir=str(tmp_path),
        early_stop=0,
    )
    assert model.run_eval(test_file, num_ngs=4)["group_auc"] > 0.8

    # the best checkpoint can be restored into a fresh model
    fresh = [_build_model(synthetic_sum, cell=cell, seed=s) for s in (0, 1)]
    results = [
        m.load_model(str(tmp_path)).run_eval(test_file, num_ngs=4) for m in fresh
    ]
    assert results[0] == results[1]

    out_file = str(tmp_path / "pred.txt")
    model.predict(test_file, out_file, batch_size=100)
    with open(out_file) as f:
        assert len(f.read().split()) == 20 * 5
