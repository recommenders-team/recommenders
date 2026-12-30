# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.

import pickle

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from recommenders.models.deeprec.models.sequential.pytorch.a2svd import A2SVDModel


@pytest.fixture
def vocabs(tmp_path):
    paths = {}
    for name, prefix, size in [
        ("user_vocab", "U", 3),
        ("item_vocab", "I", 9),
        ("cate_vocab", "C", 4),
    ]:
        path = tmp_path / f"{name}.pkl"
        path.write_bytes(pickle.dumps({f"{prefix}{i}": i for i in range(size)}))
        paths[name] = str(path)
    return paths


@pytest.mark.parametrize("attention_size", [None, 0, 3])
def test_a2svd_matches_unmasked_attention_and_target_order(vocabs, attention_size):
    """Compare the full forward pass with the TensorFlow equations in NumPy."""
    model = A2SVDModel(
        **vocabs,
        max_seq_length=3,
        item_embedding_dim=2,
        cate_embedding_dim=1,
        attention_size=attention_size,
        layer_sizes=[],
        init_value=0.5,
        seed=42,
    ).cpu()
    batch = {
        "users": torch.tensor([1, 2]),
        "items": torch.tensor([3, 4]),
        "cates": torch.tensor([1, 2]),
        "item_history": torch.tensor([[2, 1, 0], [3, 1, 5]]),
        "item_cate_history": torch.tensor([[3, 2, 0], [1, 2, 3]]),
        "mask": torch.tensor([[1, 1, 0], [1, 1, 1]]),
    }
    # Index 0 is a learned embedding. Even padded positions enter the softmax.
    items = model.item_lookup.weight.detach().numpy()
    cates = model.cate_lookup.weight.detach().numpy()
    history = np.concatenate(
        [items[batch["item_history"]], cates[batch["item_cate_history"]]], axis=-1
    )
    target = np.concatenate([items[batch["items"]], cates[batch["cates"]]], axis=-1)
    matrix = model.asvd_attention.attention_mat.detach().numpy()
    query = model.asvd_attention.query.detach().numpy()
    scores = history @ matrix @ query
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    pooled = (history * weights[..., None]).sum(axis=1)
    features = np.concatenate([pooled, target], axis=1)
    out = model.logit_fcn.out
    expected = features @ out.weight.detach().numpy().T + out.bias.detach().numpy()

    logits = model(batch)
    np.testing.assert_allclose(logits.detach().numpy(), expected, atol=1e-6)
    logits.sum().backward()
    for param in (model.asvd_attention.attention_mat, model.asvd_attention.query):
        assert torch.isfinite(param.grad).all()
        assert torch.count_nonzero(param.grad) > 0


def test_a2svd_rejects_incompatible_attention_size(vocabs):
    with pytest.raises(ValueError, match="attention_size"):
        A2SVDModel(**vocabs, attention_size=39)


def test_a2svd_prediction_filters_short_histories(vocabs, tmp_path):
    examples = tmp_path / "examples"
    examples.write_text(
        "1\tU1\tI3\tC1\t400000\tI1\tC1\t100000\n"
        "1\tU2\tI4\tC2\t400000\tI1,I2\tC1,C2\t100000,200000\n"
    )
    model = A2SVDModel(**vocabs, min_seq_length=2, attention_size=40, seed=42)
    scores = tmp_path / "scores"
    model.predict(str(examples), str(scores))
    assert len(scores.read_text().splitlines()) == 1


def test_a2svd_fit_evaluate_and_restore(vocabs, tmp_path):
    """Train on positives, then score two groups split across inference batches."""
    train = tmp_path / "train"
    valid = tmp_path / "valid"
    train.write_text(
        "".join(
            f"1\tU1\tI{i}\tC1\t400000\tI1,I2\tC1,C2\t100000,200000\n"
            for i in range(3, 9)
        )
    )
    valid.write_text(
        "1\tU1\tI3\tC1\t400000\tI1,I2\tC1,C2\t100000,200000\n"
        "0\tU1\tI4\tC2\t400000\tI1,I2\tC1,C2\t100000,200000\n"
        "1\tU2\tI5\tC3\t400000\tI3\tC1\t200000\n"
        "0\tU2\tI6\tC1\t400000\tI3\tC1\t200000\n"
    )
    model = A2SVDModel(**vocabs, seed=42)
    initial = model.item_lookup.weight.detach().clone()
    model.fit(
        str(train),
        str(valid),
        epochs=1,
        batch_size=6,
        train_num_ngs=2,
        valid_num_ngs=1,
        save_model=True,
        model_dir=str(tmp_path),
    )
    assert not torch.equal(initial, model.item_lookup.weight)
    metrics = model.run_eval(str(valid), num_ngs=1, batch_size=3)
    assert 0 <= metrics["group_auc"] <= 1
    assert 0 <= metrics["ndcg@2"] <= 1

    restored = A2SVDModel(**vocabs, seed=0).load_model(str(tmp_path))
    model.predict(str(valid), str(tmp_path / "scores"), batch_size=3)
    restored.predict(str(valid), str(tmp_path / "restored"), batch_size=3)
    scores = np.loadtxt(tmp_path / "scores")
    assert scores.shape == (4,)
    assert np.all((0 <= scores) & (scores <= 1))
    np.testing.assert_allclose(np.loadtxt(tmp_path / "restored"), scores)
