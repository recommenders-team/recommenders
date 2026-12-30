# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.

import copy
import os
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

try:
    import torch

    from recommenders.models.deeprec.io.sequential_dataset import (
        SequentialDataset,
    )
    from recommenders.models.deeprec.models.sequential.pytorch.rnn_cell import (
        Time4LSTMCell,
        time4lstm_scan,
    )
    from recommenders.models.deeprec.models.sequential.pytorch.sequential_base import (
        Attention,
        FcnNet,
        SequentialBaseModel,
    )
    from recommenders.models.deeprec.models.sequential.pytorch.sli_rec import (
        AttentionFcn,
        SLiRecModel,
    )
except ImportError:
    pass  # skip if torch is not installed


@pytest.fixture(scope="module")
def synthetic_slirec(tmp_path_factory):
    """Tiny synthetic vocabs + train/valid/test files (no Amazon download)."""
    d = tmp_path_factory.mktemp("slirec_pt")
    n_items = 40
    # index 0 is reserved for OOV/PAD, so vocab length exceeds the max real index
    userdict = {f"U{i}": i for i in range(0, 11)}
    itemdict = {f"I{i}": i for i in range(0, n_items + 1)}
    catedict = {f"C{i}": i for i in range(0, 6)}
    paths = {}
    for name, dct in [
        ("user_vocab.pkl", userdict),
        ("item_vocab.pkl", itemdict),
        ("category_vocab.pkl", catedict),
    ]:
        p = os.path.join(d, name)
        with open(p, "wb") as f:
            pickle.dump(dct, f)
        paths[name] = p

    rng = np.random.RandomState(0)

    def hist(n):
        items = ",".join(f"I{rng.randint(1, n_items + 1)}" for _ in range(n))
        cates = ",".join(f"C{rng.randint(1, 6)}" for _ in range(n))
        base = 1300000000
        times = ",".join(str(base + k * 86400 * 3) for k in range(n))
        return items, cates, times

    def line(label, item, cate, hlen):
        u = f"U{rng.randint(1, 11)}"
        items, cates, times = hist(hlen)
        t = 1300000000 + hlen * 86400 * 5
        return f"{label}\t{u}\t{item}\t{cate}\t{t}\t{items}\t{cates}\t{times}"

    # train: positives only (need_sample generates negatives in-batch)
    with open(os.path.join(d, "train_data"), "w") as f:
        for _ in range(60):
            f.write(
                line(1, f"I{rng.randint(1, n_items + 1)}", "C1", rng.randint(2, 8))
                + "\n"
            )

    # valid/test: groups of (1 pos + 4 neg) consecutive lines
    def grouped(path, n_groups, num_ngs):
        with open(path, "w") as f:
            for _ in range(n_groups):
                pos = f"I{rng.randint(1, n_items + 1)}"
                hlen = rng.randint(2, 8)
                f.write(line(1, pos, "C1", hlen) + "\n")
                for _ in range(num_ngs):
                    f.write(
                        line(0, f"I{rng.randint(1, n_items + 1)}", "C1", hlen) + "\n"
                    )

    grouped(os.path.join(d, "valid_data"), 8, 4)
    grouped(os.path.join(d, "test_data"), 8, 4)

    return {
        "dir": str(d),
        "user_vocab": paths["user_vocab.pkl"],
        "item_vocab": paths["item_vocab.pkl"],
        "cate_vocab": paths["category_vocab.pkl"],
    }


def _build_model(paths, **overrides):
    kwargs = dict(
        user_vocab=paths["user_vocab"],
        item_vocab=paths["item_vocab"],
        cate_vocab=paths["cate_vocab"],
        item_embedding_dim=32,
        cate_embedding_dim=8,
        user_embedding_dim=16,
        hidden_size=40,
        attention_size=40,
        max_seq_length=50,
        seed=42,
    )
    kwargs.update(overrides)
    return SLiRecModel(**kwargs)


# --------------------------- Time4LSTMCell ---------------------------


def test_time4lstm_cell_matches_manual_equations():
    torch.manual_seed(0)
    b, d, h = 3, 5, 4
    cell = Time4LSTMCell(d, h)
    inputs = torch.randn(b, d + 2)
    c_prev, m_prev = torch.randn(b, h), torch.randn(b, h)

    m, (c, m2) = cell(inputs, (c_prev, m_prev))

    # manual reference of the gate equations
    x = inputs[:, :d]
    t_last, t_now = inputs[:, d : d + 1], inputs[:, d + 1 : d + 2]
    tni = torch.tanh(t_now * cell.time_input_w1 + cell.time_input_bias1)
    tli = torch.tanh(t_last * cell.time_input_w2 + cell.time_input_bias2)
    tns = x @ cell.time_kernel_w1 + tni @ cell.time_kernel_t1 + cell.time_bias1
    tls = x @ cell.time_kernel_w2 + tli @ cell.time_kernel_t2 + cell.time_bias2
    i, j, f, o = torch.split(
        torch.cat([x, m_prev], 1) @ cell.W_lstm + cell.b_lstm, h, dim=1
    )
    o = o + tni @ cell.o_kernel_t1 + tli @ cell.o_kernel_t2
    c_ref = torch.sigmoid(f + 1.0) * torch.sigmoid(tls) * c_prev + torch.sigmoid(
        i
    ) * torch.sigmoid(tns) * torch.tanh(j)
    m_ref = torch.sigmoid(o) * torch.tanh(c_ref)

    assert torch.allclose(m, m_ref, atol=1e-6)
    assert torch.allclose(c, c_ref, atol=1e-6)
    assert torch.allclose(m, m2)


def test_time4lstm_cell_time_columns_not_symmetric():
    """time_to_now (col -1) and time_from_first_action (col -2) must differ in effect."""
    torch.manual_seed(1)
    b, d, h = 2, 4, 3
    cell = Time4LSTMCell(d, h)
    inp = torch.randn(b, d + 2)
    state = (torch.zeros(b, h), torch.zeros(b, h))
    swapped = inp.clone()
    swapped[:, -1], swapped[:, -2] = inp[:, -2], inp[:, -1]
    m1, _ = cell(inp, state)
    m2, _ = cell(swapped, state)
    assert not torch.allclose(m1, m2)


def test_time4lstm_scan_zeros_padded_steps():
    torch.manual_seed(2)
    b, t, d, h = 3, 6, 4, 5
    cell = Time4LSTMCell(d, h)
    inputs = torch.randn(b, t, d + 2)
    seq_len = torch.tensor([t, t - 2, 3])
    out = time4lstm_scan(cell, inputs, seq_len)
    assert out.shape == (b, t, h)
    for row in range(b):
        pad = out[row, seq_len[row] :]
        if pad.numel():
            assert torch.count_nonzero(pad) == 0


# --------------------------- Attention blocks ---------------------------


def test_asvd_attention_weights_sum_to_one_over_time():
    torch.manual_seed(3)
    b, t, e = 2, 5, 8
    att = Attention(e, e, "tnormal", 0.01)
    inputs = torch.randn(b, t, e)
    # recompute weights to assert they form a softmax over T (incl. padding)
    ai = torch.einsum("bte,ef->btf", inputs, att.attention_mat)
    logits = torch.einsum("btf,f->bt", ai, att.query)
    w = torch.softmax(logits, dim=-1)
    assert torch.allclose(w.sum(dim=1), torch.ones(b), atol=1e-5)
    out = att(inputs)
    assert out.shape == (b, t, e)


def test_attention_fcn_masks_padded_positions():
    torch.manual_seed(4)
    b, t, h, e = 2, 5, 6, 6
    afcn = AttentionFcn(
        h, e, [8, 4], ["relu", "relu"], [0.0, 0.0], True, False, "tnormal", 0.01
    )
    afcn.eval()
    query = torch.randn(b, e)
    user_emb = torch.randn(b, t, h)
    mask = torch.ones(b, t)
    mask[:, 3:] = 0.0  # last two steps padded
    out = afcn(query, user_emb, mask)
    # weights on padded positions must be ~0, so those rows contribute ~0
    assert out.shape == (b, t, h)
    assert torch.allclose(out[:, 3:], torch.zeros(b, t - 3, h), atol=1e-5)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
@pytest.mark.parametrize("valid_steps", [0, 3, 5])
def test_attention_mask_is_representable_in_score_dtype(dtype, valid_steps):
    if dtype == "float16":
        try:
            probe = torch.ones(2, 2, dtype=torch.float16, requires_grad=True)
            torch.nn.functional.linear(probe, probe).sum().backward()
        except RuntimeError:
            pytest.skip(
                "This PyTorch version has no CPU float16 linear/backward kernel"
            )
    torch.manual_seed(19)
    attention = AttentionFcn(
        4, 4, [8, 4], ["relu", "relu"], [0.0, 0.0], False, False, "tnormal", 0.01
    ).eval()
    reference = copy.deepcopy(attention)
    dtype = getattr(torch, dtype)
    attention.to(dtype=dtype)
    query = torch.randn(2, 4).to(dtype).requires_grad_()
    history = torch.randn(2, 5, 4).to(dtype).requires_grad_()
    mask = torch.arange(5).unsqueeze(0).expand(2, -1) < valid_steps

    output = attention(query, history, mask)
    expected = reference(query.detach().float(), history.detach().float(), mask)
    torch.testing.assert_close(output.float(), expected, rtol=0.02, atol=0.002)
    assert torch.isfinite(output).all()
    if 0 < valid_steps < 5:
        assert torch.count_nonzero(output[:, valid_steps:]) == 0
    output.square().sum().backward()
    for value in [query, history, *attention.parameters()]:
        assert value.grad is not None and torch.isfinite(value.grad).all()


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_slirec_cpu_autocast_forward_and_training_step(synthetic_slirec, dtype):
    try:
        with torch.autocast("cpu", dtype=getattr(torch, dtype)):
            probe = torch.nn.functional.linear(torch.ones(2, 2), torch.ones(2, 2))
    except RuntimeError:
        pytest.skip(
            "This PyTorch version does not support the requested CPU autocast dtype"
        )
    if probe.dtype != getattr(torch, dtype):
        pytest.skip(
            "This PyTorch version does not enable the requested CPU autocast dtype"
        )
    model = _build_model(synthetic_slirec, enable_BN=False, user_dropout=False).to(
        "cpu"
    )
    np_batch = next(
        batch
        for batch in model.iterator.load_data_from_file(
            os.path.join(synthetic_slirec["dir"], "test_data"),
            batch_size=10,
            batch_num_ngs=0,
        )
        if batch
    )
    batch = {key: value.cpu() for key, value in model._to_tensors(np_batch).items()}
    with torch.no_grad():
        expected = model(batch)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    before = model.logit_fcn.out.bias.detach().clone()
    with torch.autocast("cpu", dtype=getattr(torch, dtype)):
        output = model(batch)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            output, batch["labels"]
        )
    torch.testing.assert_close(output.float(), expected, rtol=0.02, atol=0.002)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
    optimizer.step()
    assert not torch.equal(model.logit_fcn.out.bias, before)
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())


def test_fcn_net_output_shape_2d_and_3d():
    net = FcnNet(12, [8, 4], ["relu", "relu"], [0.0, 0.0], True, True, "tnormal", 0.01)
    net.eval()
    assert net(torch.randn(7, 12)).shape == (7, 1)
    assert net(torch.randn(7, 5, 12)).shape == (7, 5, 1)


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
@pytest.mark.parametrize("gap", [20.0, 1000.0])
def test_pairwise_loss_and_gradients_remain_finite(dtype, gap):
    dtype = getattr(torch, dtype)
    if dtype == torch.float16:
        try:
            probe = torch.ones(1, 2, dtype=dtype, requires_grad=True)
            torch.log_softmax(probe, dim=-1).sum().backward()
        except RuntimeError:
            pytest.skip(
                "This PyTorch version has no CPU float16 log-softmax/backward kernel"
            )
    logits = torch.tensor(
        [[-gap, gap, 0.0], [gap, 0.0, -gap]], dtype=dtype, requires_grad=True
    )
    labels = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=dtype)
    reference_logits = logits.detach().double().requires_grad_()
    expected = torch.nn.functional.cross_entropy(reference_logits, torch.tensor([0, 2]))
    loss = SequentialBaseModel._softmax_loss(
        SimpleNamespace(train_num_ngs=2), logits, labels
    )
    tolerance = 0.002 if dtype == torch.float16 else 1e-6
    torch.testing.assert_close(loss.double(), expected, rtol=tolerance, atol=tolerance)
    loss.backward()
    expected.backward()
    assert torch.isfinite(logits.grad).all()
    torch.testing.assert_close(
        logits.grad.double(), reference_logits.grad, rtol=tolerance, atol=tolerance
    )


@pytest.mark.parametrize(
    "labels",
    [[[1, 0, 0], [0, 1, 0]], [[1, 1, 0], [0, 0, 0]], [[0.5, -1, 1], [0, 1, 0]]],
)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_pairwise_loss_preserves_positive_mask_and_group_reduction(labels, dtype):
    dtype = getattr(torch, dtype)
    logits = torch.tensor(
        [[0.2, 0.8, -1.2], [-0.5, 1.4, 0.1]], dtype=dtype, requires_grad=True
    )
    labels = torch.tensor(labels, dtype=dtype)
    probabilities = torch.softmax(logits, dim=-1)
    expected = (
        -3
        * torch.where(labels == 1.0, probabilities, torch.ones_like(probabilities))
        .log()
        .mean()
    )
    actual = SequentialBaseModel._softmax_loss(
        SimpleNamespace(train_num_ngs=2), logits, labels
    )
    torch.testing.assert_close(actual, expected)
    expected_gradient = torch.autograd.grad(expected, logits, retain_graph=True)[0]
    actual_gradient = torch.autograd.grad(actual, logits)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient)


def test_pairwise_loss_supports_real_slirec_optimization(synthetic_slirec):
    model = _build_model(
        synthetic_slirec, enable_BN=False, user_dropout=False, init_value=2.0
    ).to("cpu")
    model.train_num_ngs = 4
    np_batch = next(
        batch
        for batch in model.iterator.load_data_from_file(
            os.path.join(synthetic_slirec["dir"], "test_data"),
            batch_size=10,
            batch_num_ngs=0,
        )
        if batch
    )
    batch = model._to_tensors(np_batch)
    logits = model(batch)
    # A valid training group whose positive currently has the lowest model score.
    grouped = logits.view(-1, 5)
    labels = torch.zeros_like(grouped)
    labels.scatter_(1, grouped.argmin(dim=1, keepdim=True), 1.0)
    expected = torch.nn.functional.cross_entropy(grouped, labels.argmax(dim=1))
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-6)
    before = model.logit_fcn.out.weight.detach().clone()
    loss = model._softmax_loss(logits, labels)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
    optimizer.step()
    assert not torch.equal(model.logit_fcn.out.weight, before)
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())


# --------------------------- Dataset ---------------------------


def test_dataset_time_features_floor_and_log(synthetic_slirec):
    ds = SequentialDataset(
        synthetic_slirec["user_vocab"],
        synthetic_slirec["item_vocab"],
        synthetic_slirec["cate_vocab"],
        max_seq_length=50,
    )
    # two history stamps 1 day apart, current 2 days after last
    line = "1\tU1\tI1\tC1\t1300172800\tI2,I3\tC1,C1\t1300000000,1300086400"
    parsed = ds.parser_one_line(line)
    _, _, _, _, item_hist, cate_hist, cur, tdiff, tffa, ttn = parsed
    assert item_hist == [2, 3]
    # time_to_now: (cur - t)/86400 floored at 0.5 then log
    expected_ttn = np.log(
        [max((cur - 1300000000) / 86400, 0.5), max((cur - 1300086400) / 86400, 0.5)]
    )
    assert np.allclose(ttn, expected_ttn)
    assert len(tdiff) == len(tffa) == len(ttn) == 2


def test_dataset_eval_batch_shapes_and_mask(synthetic_slirec):
    ds = SequentialDataset(
        synthetic_slirec["user_vocab"],
        synthetic_slirec["item_vocab"],
        synthetic_slirec["cate_vocab"],
        max_seq_length=50,
    )
    batch = next(
        b
        for b in ds.load_data_from_file(
            os.path.join(synthetic_slirec["dir"], "test_data"),
            batch_size=100,
            batch_num_ngs=0,
        )
        if b
    )
    n = batch["labels"].shape[0]
    assert batch["item_history"].shape == (n, 50)
    assert batch["mask"].shape == (n, 50)
    # mask row sum equals number of valid history steps (>=1)
    assert (batch["mask"].sum(axis=1) >= 1).all()


def test_dataset_train_negative_sampling_pattern(synthetic_slirec):
    ds = SequentialDataset(
        synthetic_slirec["user_vocab"],
        synthetic_slirec["item_vocab"],
        synthetic_slirec["cate_vocab"],
        max_seq_length=50,
    )
    batch = next(
        b
        for b in ds.load_data_from_file(
            os.path.join(synthetic_slirec["dir"], "train_data"),
            batch_size=100,
            batch_num_ngs=4,
        )
        if b
    )
    labels = batch["labels"].reshape(-1, 5)
    assert (labels[:, 0] == 1).all()  # positive first
    assert (labels[:, 1:] == 0).all()  # then negatives
    # history is duplicated across the group
    ih = batch["item_history"].reshape(-1, 5, 50)
    assert (ih[:, 0:1] == ih).all()


# --------------------------- Model ---------------------------


def _full_time4lstm_scan(cell, inputs, sequence_length):
    """Reference the original full-width unroll, including padded state updates."""
    b, t, _ = inputs.shape
    c = inputs.new_zeros(b, cell.num_units)
    m = inputs.new_zeros(b, cell.num_units)
    lengths = sequence_length.to(inputs.device).view(b, 1)
    outputs = []
    for step in range(t):
        next_m, (next_c, _) = cell(inputs[:, step], (c, m))
        valid = (step < lengths).to(inputs.dtype)
        m = valid * next_m + (1 - valid) * m
        c = valid * next_c + (1 - valid) * c
        outputs.append(valid * next_m)
    return torch.stack(outputs, dim=1)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "lengths,expected_calls",
    [
        ([0, 0, 0], 1),
        ([0, 2, 4], 4),
        ([1, 1, 1], 1),
        ([6, 6, 6], 6),
        ([9, -2, 2], 6),
        ([], 6),
    ],
)
def test_time4lstm_bounded_scan_preserves_outputs_and_gradients(
    dtype, lengths, expected_calls
):
    dtype = getattr(torch, dtype)
    torch.manual_seed(31)
    cell = Time4LSTMCell(4, 5).to(dtype=dtype)
    reference = copy.deepcopy(cell)
    # Exercise strided input and length views, including an empty batch.
    inputs = torch.randn(len(lengths), 6, 12, dtype=dtype)[:, :, ::2]
    inputs.requires_grad_()
    ref_inputs = inputs.detach().clone().requires_grad_()
    seq_len = torch.tensor(lengths, dtype=torch.long).repeat_interleave(2)[::2]
    calls = []
    hook = cell.register_forward_hook(lambda module, args, out: calls.append(1))
    actual = time4lstm_scan(cell, inputs, seq_len)
    hook.remove()
    expected = _full_time4lstm_scan(reference, ref_inputs, seq_len)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape == (len(lengths), 6, 5)
    weights = torch.randn_like(expected)
    (actual * weights).sum().backward()
    (expected * weights).sum().backward()
    torch.testing.assert_close(inputs.grad, ref_inputs.grad)
    for parameter, ref_parameter in zip(cell.parameters(), reference.parameters()):
        # All-padding batches must still produce zero gradients, not detach the
        # result or leave the cell parameters without a gradient tensor.
        assert parameter.grad is not None
        torch.testing.assert_close(parameter.grad, ref_parameter.grad)
    assert len(calls) == expected_calls


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("empty_history", [False, True])
def test_slirec_bounded_scan_preserves_optimizer_step(
    synthetic_slirec, monkeypatch, dtype, empty_history
):
    dtype = getattr(torch, dtype)
    model = _build_model(
        synthetic_slirec, init_value=0.2, enable_BN=False, user_dropout=False
    ).to(dtype=dtype)
    reference = copy.deepcopy(model)
    batch = model._to_tensors(
        next(
            model.iterator.load_data_from_file(
                os.path.join(synthetic_slirec["dir"], "test_data"), batch_size=8
            )
        )
    )
    batch = {
        key: value.to(dtype=dtype) if value.is_floating_point() else value
        for key, value in batch.items()
    }
    if empty_history:
        for key in [
            "mask",
            "item_history",
            "item_cate_history",
            "time_from_first_action",
            "time_to_now",
        ]:
            batch[key].zero_()
    calls = []
    hook = model.cell.register_forward_hook(lambda module, args, out: calls.append(1))
    actual = model(batch)
    hook.remove()
    with monkeypatch.context() as context:
        context.setattr(
            "recommenders.models.deeprec.models.sequential.pytorch.sli_rec.time4lstm_scan",
            _full_time4lstm_scan,
        )
        expected = reference(batch)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    optimizers = [
        torch.optim.Adam(m.parameters(), lr=0.001) for m in (model, reference)
    ]
    for prediction in [actual, expected]:
        torch.nn.functional.binary_cross_entropy_with_logits(
            prediction, batch["labels"]
        ).backward()
    for parameter, ref_parameter in zip(model.parameters(), reference.parameters()):
        if ref_parameter.grad is None:
            assert parameter.grad is None
        else:
            assert torch.isfinite(parameter.grad).all()
            torch.testing.assert_close(parameter.grad, ref_parameter.grad)
    for optimizer in optimizers:
        optimizer.step()
    for parameter, ref_parameter in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter, ref_parameter)
    assert len(calls) == max(1, int(batch["mask"].sum(dim=1).max()))


def test_slirec_bounded_scan_preserves_file_evaluation(synthetic_slirec, monkeypatch):
    model = _build_model(synthetic_slirec, init_value=0.2)
    filename = os.path.join(synthetic_slirec["dir"], "test_data")
    calls = []
    hook = model.cell.register_forward_hook(lambda module, args, out: calls.append(1))
    actual = model.run_eval(filename, num_ngs=4, batch_size=100)
    hook.remove()
    with monkeypatch.context() as context:
        context.setattr(
            "recommenders.models.deeprec.models.sequential.pytorch.sli_rec.time4lstm_scan",
            _full_time4lstm_scan,
        )
        expected = model.run_eval(filename, num_ngs=4, batch_size=100)
    assert actual == expected
    assert len(calls) == 7  # All 40 examples have at most seven observed steps.


def test_slirec_dimension_coupling_asserted(synthetic_slirec):
    with pytest.raises(ValueError):
        _build_model(synthetic_slirec, hidden_size=64)  # != item(32)+cate(8)=40


def test_slirec_forward_shapes(synthetic_slirec):
    model = _build_model(synthetic_slirec)
    ds = model.iterator
    np_batch = next(
        b
        for b in ds.load_data_from_file(
            os.path.join(synthetic_slirec["dir"], "test_data"),
            batch_size=100,
            batch_num_ngs=0,
        )
        if b
    )
    batch = model._to_tensors(np_batch)
    with torch.no_grad():
        logit = model.forward(batch)
    n = np_batch["labels"].shape[0]
    assert logit.shape == (n, 1)


@pytest.mark.parametrize("batch_num_ngs", [0, 2])
@pytest.mark.parametrize(
    "maximum, history_length", [(5, 1), (5, 2), (5, 5), (5, 7), (1, 1), (1, 3)]
)
def test_slirec_fusion_uses_latest_observed_time(
    synthetic_slirec, tmp_path, maximum, history_length, batch_num_ngs
):
    model = _build_model(
        synthetic_slirec, max_seq_length=maximum, enable_BN=False, user_dropout=False
    ).eval()
    start, day = 1300000000, 86400
    latest = start + (history_length - 1) * day
    items = ",".join(f"I{i + 1}" for i in range(history_length))
    categories = ",".join(["C1"] * history_length)
    timestamps = ",".join(str(start + i * day) for i in range(history_length))
    data = tmp_path / "recency.tsv"
    data.write_text(
        "\n".join(
            f"1\tU1\tI{target}\tC1\t{latest + 3 * day}\t"
            f"{items}\t{categories}\t{timestamps}"
            for target in range(1, 9)
        )
        + "\n"
    )
    batch = model._to_tensors(
        next(
            model.iterator.load_data_from_file(
                str(data), batch_size=8, batch_num_ngs=batch_num_ngs
            )
        )
    )
    observed = []
    hook = model.fcn_alpha.register_forward_pre_hook(
        lambda module, args: observed.append(args[0].detach().clone())
    )
    with torch.no_grad():
        model(batch)
    hook.remove()
    assert len(observed) == 1
    assert observed[0].shape[0] == 8 * (batch_num_ngs + 1)
    torch.testing.assert_close(
        observed[0][:, -1],
        torch.full_like(observed[0][:, -1], np.log(3.0)),
    )


def test_slirec_fusion_ignores_padding_with_mixed_histories(
    synthetic_slirec,
):
    model = _build_model(
        synthetic_slirec, max_seq_length=5, enable_BN=False, user_dropout=False
    ).eval()
    batch = model._to_tensors(
        next(
            model.iterator.load_data_from_file(
                os.path.join(synthetic_slirec["dir"], "test_data"), batch_size=4
            )
        )
    )
    lengths = [1, 1, 3, 5]
    batch["mask"].zero_()
    batch["time_to_now"] = torch.full((4, 5), 123.0, device=model.device)
    for row, length in enumerate(lengths):
        batch["mask"][row, :length] = 1
        batch["time_to_now"][row, :length] = torch.arange(
            length, 0, -1, dtype=torch.float32, device=model.device
        )
    observed = []
    hook = model.fcn_alpha.register_forward_pre_hook(
        lambda module, args: observed.append(args[0].detach().clone())
    )
    with torch.no_grad():
        output = model(batch)
    hook.remove()
    assert torch.isfinite(output).all()
    torch.testing.assert_close(observed[0][:, -1], torch.ones(4, device=model.device))


def test_slirec_empty_history_keeps_other_predictions(synthetic_slirec):
    model = _build_model(
        synthetic_slirec, init_value=0.2, enable_BN=False, user_dropout=False
    ).eval()
    batch = model._to_tensors(
        next(
            model.iterator.load_data_from_file(
                os.path.join(synthetic_slirec["dir"], "test_data"), batch_size=8
            )
        )
    )
    with torch.no_grad():
        expected = model(batch)
        for key in [
            "mask",
            "item_history",
            "item_cate_history",
            "time_from_first_action",
            "time_to_now",
        ]:
            batch[key][3].zero_()
        actual = model(batch)
    others = [row for row in range(8) if row != 3]
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual[others], expected[others])


def test_slirec_fit_and_eval_smoke(synthetic_slirec):
    model = _build_model(synthetic_slirec)
    d = synthetic_slirec["dir"]
    model.fit(
        os.path.join(d, "train_data"),
        os.path.join(d, "valid_data"),
        epochs=1,
        batch_size=100,
        train_num_ngs=4,
        valid_num_ngs=4,
    )
    res = model.run_eval(os.path.join(d, "test_data"), num_ngs=4, batch_size=100)
    for key in [
        "auc",
        "logloss",
        "mean_mrr",
        "ndcg@2",
        "ndcg@4",
        "ndcg@6",
        "group_auc",
    ]:
        assert key in res


@pytest.mark.parametrize("num_ngs", [1, 2, 4])
@pytest.mark.parametrize("batch_size", [1, 3, 8, 16, 32, 100])
def test_slirec_cross_batch_ranking_groups(
    synthetic_slirec, tmp_path, num_ngs, batch_size
):
    # Keep the positive and the requested number of negatives from every group.
    # In particular, the last inference batch need not contain a complete group.
    with open(os.path.join(synthetic_slirec["dir"], "test_data")) as source:
        lines = source.readlines()
    filename = tmp_path / "groups.tsv"
    filename.write_text(
        "".join(line for index, line in enumerate(lines) if index % 5 <= num_ngs)
    )
    model = _build_model(synthetic_slirec, max_seq_length=8, init_value=0.2)
    expected = model.run_eval(str(filename), num_ngs=num_ngs, batch_size=100)
    actual = model.run_eval(str(filename), num_ngs=num_ngs, batch_size=batch_size)
    assert actual == expected
    assert len(actual) == 7  # Pointwise metrics and all five ranking metrics.


@pytest.mark.parametrize("batch_size", [8, 16])
def test_slirec_cross_batch_validation_during_fit(synthetic_slirec, batch_size):
    model = _build_model(
        synthetic_slirec,
        max_seq_length=8,
        init_value=0.1,
        enable_BN=False,
        user_dropout=False,
    )
    original = model.item_lookup.weight.detach().clone()
    model.fit(
        os.path.join(synthetic_slirec["dir"], "train_data"),
        os.path.join(synthetic_slirec["dir"], "valid_data"),
        epochs=1,
        batch_size=batch_size,
        train_num_ngs=4,
        valid_num_ngs=4,
    )
    assert not torch.equal(model.item_lookup.weight, original)
    assert model.best_epoch == 1
    filename = os.path.join(synthetic_slirec["dir"], "test_data")
    assert model.run_eval(filename, num_ngs=4) == model.run_eval(
        filename, num_ngs=4, batch_size=100
    )


def test_slirec_cross_batch_groups_after_history_filter(synthetic_slirec):
    model = _build_model(synthetic_slirec, max_seq_length=8, init_value=0.2)
    model.min_seq_length = 4
    filename = os.path.join(synthetic_slirec["dir"], "test_data")
    # The fixture assigns the same history length to every member of a group,
    # so filtering removes complete groups without changing their boundaries.
    expected = model.run_eval(filename, num_ngs=4, batch_size=100)
    assert model.run_eval(filename, num_ngs=4, batch_size=8) == expected


def test_slirec_cross_batch_incomplete_file_still_rejected(synthetic_slirec, tmp_path):
    with open(os.path.join(synthetic_slirec["dir"], "test_data")) as source:
        lines = source.readlines()
    filename = tmp_path / "incomplete.tsv"
    filename.write_text("".join(lines[:-1]))
    model = _build_model(synthetic_slirec, max_seq_length=8)
    with pytest.raises(ValueError, match="reshape"):
        model.run_eval(str(filename), num_ngs=4, batch_size=8)


def _device_batch(model, paths):
    return next(
        batch
        for batch in model.iterator.load_data_from_file(
            os.path.join(paths["dir"], "test_data"),
            batch_size=10,
            batch_num_ngs=0,
        )
        if batch
    )


@pytest.mark.parametrize("move", ["to", "to_empty"])
def test_slirec_device_follows_native_moves(synthetic_slirec, move):
    model = _build_model(synthetic_slirec)
    getattr(model, move)(device="meta")
    assert model.device == model.item_lookup.weight.device == torch.device("meta")


def test_slirec_migrated_batch_runs_native_forward(synthetic_slirec):
    model = _build_model(synthetic_slirec, enable_BN=False, user_dropout=False)
    arrays = _device_batch(model, synthetic_slirec)
    model.to("meta")
    batch = model._to_tensors(arrays)
    # Meta executes the real operators and detects mixed-device inputs without
    # requiring CUDA. It checks placement and shapes, not numerical values.
    output = model(batch)
    assert output.shape == (len(arrays["labels"]), 1)
    assert output.device == torch.device("meta")
    assert all(tensor.device == output.device for tensor in batch.values())
    assert batch["items"].dtype == torch.long
    assert batch["labels"].dtype == torch.float32


def test_slirec_migrated_regularizer_uses_model_device(synthetic_slirec):
    model = _build_model(synthetic_slirec).to("meta")
    assert model._regular_loss({}).device == torch.device("meta")
    model.layer_l2 = 0.01
    assert model._regular_loss({}).device == torch.device("meta")


def _check_cpu_inference_and_training(model, paths, checkpoint, prediction_path):
    model.load_model(str(checkpoint))
    model.eval()
    batch = model._to_tensors(_device_batch(model, paths))
    assert model.device == torch.device("cpu")
    assert all(tensor.device.type == "cpu" for tensor in batch.values())
    with torch.no_grad():
        expected = torch.sigmoid(model(batch)).numpy().reshape(-1)
    model.predict(
        os.path.join(paths["dir"], "test_data"), str(prediction_path), batch_size=10
    )
    actual = np.loadtxt(prediction_path)
    np.testing.assert_allclose(actual[: len(expected)], expected, rtol=1e-6)
    assert np.isfinite(actual).all()
    model.embed_l2 = model.layer_l2 = 0.01
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    optimizer.zero_grad(set_to_none=True)
    before = model.logit_fcn.out.bias.detach().clone()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        model(batch), batch["labels"]
    ) + model._regular_loss(batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
    optimizer.step()
    assert not torch.equal(model.logit_fcn.out.bias, before)
    return actual


def test_slirec_device_round_trip_restores_cpu_predictions(synthetic_slirec, tmp_path):
    model = _build_model(synthetic_slirec, enable_BN=False, user_dropout=False).cpu()
    checkpoint = tmp_path / "model.pt"
    torch.save(model.state_dict(), checkpoint)
    expected = _check_cpu_inference_and_training(
        model, synthetic_slirec, checkpoint, tmp_path / "before.txt"
    )
    keys = tuple(model.state_dict())
    model.to("meta").to_empty(device="cpu")
    actual = _check_cpu_inference_and_training(
        model, synthetic_slirec, checkpoint, tmp_path / "after.txt"
    )
    np.testing.assert_array_equal(actual, expected)
    assert tuple(model.state_dict()) == keys


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA device")
@pytest.mark.parametrize("move", ["cpu", "to"])
def test_slirec_device_cuda_to_cpu(synthetic_slirec, tmp_path, move):
    model = _build_model(synthetic_slirec, enable_BN=False, user_dropout=False)
    assert model.item_lookup.weight.device.type == "cuda"
    checkpoint = tmp_path / "model.pt"
    torch.save(model.state_dict(), checkpoint)
    model.cpu() if move == "cpu" else model.to("cpu")
    _check_cpu_inference_and_training(
        model, synthetic_slirec, checkpoint, tmp_path / "predictions.txt"
    )


@pytest.mark.parametrize(
    "metric, scores, best_epoch, epochs_seen",
    [
        ("logloss", [0.6, 0.4, 0.5, 0.3], 2, 3),
        ("rmse", [0.6, 0.4, 0.5, 0.3], 2, 3),
        ("auc", [0.2, 0.8, 0.7, 0.9], 2, 3),
        ("ndcg@2", [0.0, 0.5, 0.4, 0.8], 2, 3),
        ("f1", [0.0, 0.0, 0.0], 1, 2),
        ("logloss", [0.0, 0.0, 0.0], 1, 2),
        ("auc", [0.5, float("nan"), 0.8], 1, 2),
        ("rmse", [0.5, 0.4, float("nan"), 0.3], 2, 3),
    ],
)
def test_slirec_checkpoint_direction_and_patience(
    synthetic_slirec, tmp_path, monkeypatch, metric, scores, best_epoch, epochs_seen
):
    model = _build_model(
        synthetic_slirec, max_seq_length=8, enable_BN=False, user_dropout=False
    )
    observed_states = []

    def evaluate(*args, **kwargs):
        observed_states.append(
            {name: value.detach().clone() for name, value in model.state_dict().items()}
        )
        return {metric: scores[len(observed_states) - 1]}

    # Prescribed metric trajectories isolate checkpoint and patience semantics;
    # the public training loop still performs real forward/backward/Adam steps.
    monkeypatch.setattr(model, "run_eval", evaluate)
    model.fit(
        os.path.join(synthetic_slirec["dir"], "train_data"),
        os.path.join(synthetic_slirec["dir"], "valid_data"),
        epochs=len(scores),
        batch_size=60,
        train_num_ngs=4,
        valid_num_ngs=4,
        eval_metric=metric,
        early_stop=1,
        save_model=True,
        model_dir=str(tmp_path),
    )
    assert model.best_epoch == best_epoch
    assert len(observed_states) == epochs_seen
    saved = torch.load(tmp_path / "best_model", weights_only=True)
    for name, expected in observed_states[best_epoch - 1].items():
        torch.testing.assert_close(saved[name], expected)


@pytest.mark.parametrize("metric", ["logloss", "rmse", "auc"])
def test_slirec_checkpoint_matches_actual_validation_optimum(
    synthetic_slirec, tmp_path, monkeypatch, metric
):
    model = _build_model(
        synthetic_slirec,
        max_seq_length=8,
        init_value=0.1,
        enable_BN=False,
        user_dropout=False,
    )
    observed = []
    states = []
    original_eval = model.run_eval

    def record_actual_evaluation(*args, **kwargs):
        result = original_eval(*args, **kwargs)
        observed.append(result[metric])
        states.append(
            {name: value.detach().clone() for name, value in model.state_dict().items()}
        )
        return result

    monkeypatch.setattr(model, "run_eval", record_actual_evaluation)
    model.fit(
        os.path.join(synthetic_slirec["dir"], "train_data"),
        os.path.join(synthetic_slirec["dir"], "valid_data"),
        epochs=3,
        batch_size=60,
        learning_rate=0.005,
        train_num_ngs=4,
        valid_num_ngs=4,
        eval_metric=metric,
        metrics=["auc", "logloss", "rmse"],
        early_stop=0,
        save_model=True,
        model_dir=str(tmp_path),
    )
    assert len(set(observed)) > 1  # exercise an actual choice between checkpoints
    optimum = np.argmax(observed) if metric == "auc" else np.argmin(observed)
    assert model.best_epoch == optimum + 1
    restored = _build_model(
        synthetic_slirec,
        max_seq_length=8,
        init_value=0.1,
        enable_BN=False,
        user_dropout=False,
    ).load_model(str(tmp_path))
    for name, expected in states[optimum].items():
        torch.testing.assert_close(restored.state_dict()[name], expected)
    result = restored.run_eval(
        os.path.join(synthetic_slirec["dir"], "valid_data"),
        num_ngs=4,
        batch_size=60,
        metrics=["auc", "logloss", "rmse"],
    )
    assert result[metric] == observed[optimum]
