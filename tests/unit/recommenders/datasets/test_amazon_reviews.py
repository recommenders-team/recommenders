# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.

import gzip
import pickle
import random
from collections import defaultdict

import pytest

from recommenders.datasets import amazon_reviews
from recommenders.datasets.amazon_reviews import (
    _create_instance,
    _create_item2cate,
    _create_vocab,
    _data_generating,
    _data_generating_no_history_expanding,
    _data_processing,
    _get_sampled_data,
    _meta_preprocessing,
    _negative_sampling_offline,
    _reviews_preprocessing,
    data_preprocessing,
    download_and_extract,
    get_review_data,
)

REVIEWS_URL = (
    "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews.json.gz"
)
ITEMS = [f"B{i:02d}" for i in range(12)]
ITEM_WITHOUT_META = ITEMS[-1]
CATEGORIES = {
    item: "default_cat" if item == ITEM_WITHOUT_META else f"cat{i % 3}"
    for i, item in enumerate(ITEMS)
}
# Items of each user, in chronological order
HISTORIES = {
    "A": ITEMS[0:5],
    "B": ITEMS[4:8],
    "C": ITEMS[7:12],
}


@pytest.fixture(autouse=True)
def isolate_global_state(monkeypatch):
    """The module draws from the global random generator and stores item2cate globally."""
    monkeypatch.setattr(amazon_reviews, "item2cate", {}, raising=False)
    state = random.getstate()
    random.seed(42)
    yield
    random.setstate(state)


@pytest.fixture
def raw_files(tmp_path):
    """Reviews and metadata in the raw format, with the reviews in reverse chronological order."""
    reviews = tmp_path / "reviews.json"
    meta = tmp_path / "meta.json"
    reviews.write_text(
        "".join(
            f"{ {'reviewerID': user, 'asin': item, 'unixReviewTime': time} }\n"
            for user, items in HISTORIES.items()
            for time, item in reversed(list(enumerate(items, start=1)))
        )
    )
    meta.write_text(
        "".join(
            f"{ {'asin': item, 'categories': [['Movies', category]]} }\n"
            for item, category in CATEGORIES.items()
            if item != ITEM_WITHOUT_META
        )
    )
    return str(reviews), str(meta)


@pytest.fixture
def output_files(tmp_path):
    return [str(tmp_path / name) for name in ("train", "valid", "test")]


def read_rows(path):
    with open(path) as f:
        return [line.rstrip("\n").split("\t") for line in f]


def write_rows(path, rows):
    with open(path, "w") as f:
        f.writelines("\t".join(row) + "\n" for row in rows)
    return str(path)


def make_instances(path, events_per_user):
    """Write an instance file where user A interacts with items A1, A2, ... at times 1, 2, ..."""
    return write_rows(
        path,
        [
            ["1", user, f"{user}{i}", str(i), f"cat{i}"]
            for user, count in events_per_user.items()
            for i in range(1, count + 1)
        ],
    )


def expected_row(user, position):
    """Row predicting the item at the given position from all the previous ones."""
    history = range(1, position)
    return [
        "1",
        user,
        f"{user}{position}",
        f"cat{position}",
        str(position),
        ",".join(f"{user}{i}" for i in history),
        ",".join(f"cat{i}" for i in history),
        ",".join(str(i) for i in history),
    ]


def test_reviews_preprocessing(raw_files):
    rows = read_rows(_reviews_preprocessing(raw_files[0]))

    assert len(rows) == sum(len(items) for items in HISTORIES.values())
    assert rows[0] == ["A", "B04", "5"]


def test_meta_preprocessing(raw_files):
    rows = read_rows(_meta_preprocessing(raw_files[1]))

    # Only the most specific category is kept
    assert rows == [
        [item, category]
        for item, category in CATEGORIES.items()
        if item != ITEM_WITHOUT_META
    ]


@pytest.mark.parametrize("preprocess", [_reviews_preprocessing, _meta_preprocessing])
def test_preprocessing_does_not_execute_code(tmp_path, preprocess):
    marker = tmp_path / "executed"
    raw_file = tmp_path / "raw.json"
    raw_file.write_text(f"open({str(marker)!r}, 'w')\n")

    with pytest.raises(ValueError):
        preprocess(str(raw_file))

    assert not marker.exists()


def test_create_instance(raw_files):
    reviews, meta = raw_files
    rows = read_rows(
        _create_instance(_reviews_preprocessing(reviews), _meta_preprocessing(meta))
    )

    # Sorted by time for each user, and default_cat for the items without metadata
    assert rows == [
        ["1", user, item, str(time), CATEGORIES[item]]
        for user, items in HISTORIES.items()
        for time, item in enumerate(items, start=1)
    ]


def test_data_processing(tmp_path):
    instances = make_instances(tmp_path / "instances", {"A": 4, "B": 2, "C": 1})
    rows = read_rows(_data_processing(instances))

    assert [(row[0], row[3]) for row in rows] == [
        ("train", "A1"),
        ("train", "A2"),
        ("valid", "A3"),
        ("test", "A4"),
        ("valid", "B1"),
        ("test", "B2"),
        ("test", "C1"),
    ]


def test_data_generating(tmp_path, output_files):
    instances = make_instances(tmp_path / "instances", {"A": 5, "B": 4})
    _data_generating(_data_processing(instances), *output_files)
    train, valid, test = map(read_rows, output_files)

    # One training row for each history prefix
    assert train == [expected_row("A", 2), expected_row("A", 3), expected_row("B", 2)]
    assert valid == [expected_row("A", 4), expected_row("B", 3)]
    assert test == [expected_row("A", 5), expected_row("B", 4)]


def test_data_generating_no_history_expanding(tmp_path, output_files):
    instances = make_instances(tmp_path / "instances", {"A": 5, "B": 4})
    _data_generating_no_history_expanding(_data_processing(instances), *output_files)
    train, valid, test = map(read_rows, output_files)

    # One training row for each user, and the last user is not dropped from test
    assert train == [expected_row("A", 3), expected_row("B", 2)]
    assert valid == [expected_row("A", 4), expected_row("B", 3)]
    assert test == [expected_row("A", 5), expected_row("B", 4)]


@pytest.mark.parametrize(
    "generate", [_data_generating, _data_generating_no_history_expanding]
)
def test_data_generating_does_not_mix_user_histories(tmp_path, output_files, generate):
    # B and C have no training events, and C has no history at all
    instances = make_instances(tmp_path / "instances", {"A": 4, "B": 2, "C": 1, "D": 3})
    generate(_data_processing(instances), *output_files)
    train, valid, test = map(read_rows, output_files)

    assert train == [expected_row("A", 2)]
    assert valid == [expected_row("A", 3), expected_row("D", 2)]
    assert test == [expected_row("A", 4), expected_row("B", 2), expected_row("D", 3)]


def test_create_vocab(tmp_path):
    train = write_rows(
        tmp_path / "train",
        [
            ["1", "A", "i2", "c2", "2", "i1", "c1", "1"],
            ["1", "A", "i3", "c1", "3", "i1,i2", "c1,c2", "1,2"],
            ["1", "B", "i1", "c1", "1", "", "", ""],
        ],
    )
    vocab_files = [str(tmp_path / name) for name in ("user", "item", "cate")]
    _create_vocab(train, *vocab_files)

    vocabs = []
    for path in vocab_files:
        with open(path, "rb") as f:
            vocabs.append(pickle.load(f))

    # Indices are assigned by decreasing frequency
    assert vocabs == [
        {"A": 0, "B": 1},
        {"default_mid": 0, "i1": 1, "i2": 2, "i3": 3},
        {"default_cat": 0, "c1": 1, "c2": 2},
    ]


def check_negatives(rows, num_negatives, categories):
    """Check that each positive is followed by its negatives and return the positives."""
    size = num_negatives + 1
    assert len(rows) % size == 0
    positives = rows[::size]
    for i, positive in enumerate(positives):
        negatives = rows[i * size + 1 : (i + 1) * size]
        assert positive[0] == "1"
        assert all(row[0] == "0" for row in negatives)
        assert len({row[2] for row in [positive] + negatives}) == size
        for row in negatives:
            assert row[3] == categories[row[2]]
            # User, time and history are those of the positive
            assert row[1] == positive[1]
            assert row[4:] == positive[4:]
    return positives


def test_negative_sampling_offline(tmp_path, output_files):
    instances = make_instances(tmp_path / "instances", {"A": 4, "B": 4})
    _create_item2cate(instances)
    _data_generating(_data_processing(instances), *output_files)
    _, valid, test = output_files

    # 7 is the maximum number of negatives with 8 items
    _negative_sampling_offline(
        instances, valid, test, valid_neg_nums=2, test_neg_nums=7
    )

    categories = {f"{user}{i}": f"cat{i}" for user in "AB" for i in range(1, 5)}
    assert check_negatives(read_rows(valid), 2, categories) == [
        expected_row("A", 3),
        expected_row("B", 3),
    ]
    assert check_negatives(read_rows(test), 7, categories) == [
        expected_row("A", 4),
        expected_row("B", 4),
    ]


@pytest.mark.parametrize("valid_neg_nums, test_neg_nums", [(4, 1), (1, 4)])
def test_negative_sampling_offline_not_enough_items(
    tmp_path, output_files, valid_neg_nums, test_neg_nums
):
    instances = make_instances(tmp_path / "instances", {"A": 4})
    _create_item2cate(instances)
    _data_generating(_data_processing(instances), *output_files)
    _, valid, test = output_files

    with pytest.raises(ValueError, match="distinct items"):
        _negative_sampling_offline(
            instances, valid, test, valid_neg_nums, test_neg_nums
        )

    # The files are left untouched
    assert read_rows(valid) == [expected_row("A", 3)]
    assert read_rows(test) == [expected_row("A", 4)]


@pytest.mark.parametrize("sample_rate, expected_items", [(1.0, 10), (0.5, 5)])
def test_get_sampled_data(tmp_path, sample_rate, expected_items):
    instances = make_instances(tmp_path / "instances", {"A": 6, "B": 4})
    rows = read_rows(_get_sampled_data(instances, sample_rate))

    sampled_items = {row[2] for row in rows}
    assert len(sampled_items) == expected_items
    # All the events of the sampled items are kept, in the original order
    assert rows == [row for row in read_rows(instances) if row[2] in sampled_items]


@pytest.fixture
def mock_download(monkeypatch):
    """Replace the download with a local gzip file and record the requested URLs."""
    urls = []

    def fake_download(url, filename, work_directory):
        urls.append(url)
        with gzip.open(f"{work_directory}/{filename}", "wt") as f:
            f.write("{'reviewerID': 'A', 'asin': 'B00', 'unixReviewTime': 1}\n")

    monkeypatch.setattr(amazon_reviews, "maybe_download", fake_download)
    return urls


def test_download_and_extract(tmp_path, mock_download):
    dest_path = tmp_path / "new_folder" / "reviews.json"

    for _ in range(2):
        file_path = download_and_extract("reviews.json", str(dest_path))
        assert file_path == str(dest_path)
        assert "'asin': 'B00'" in dest_path.read_text()

    # The second call uses the existing file
    assert len(mock_download) == 1
    assert mock_download[0] == REVIEWS_URL


def test_get_review_data(tmp_path, mock_download):
    # str(tmp_path) uses the separator of the platform, i.e. backslashes on Windows
    output = get_review_data(str(tmp_path / "reviews.json"))

    assert read_rows(output) == [["A", "B00", "1"]]
    assert len(mock_download) == 1
    assert mock_download[0] == REVIEWS_URL


@pytest.mark.parametrize("is_history_expanding", [True, False])
def test_data_preprocessing(tmp_path, raw_files, output_files, is_history_expanding):
    vocab_files = [str(tmp_path / name) for name in ("user", "item", "cate")]
    data_preprocessing(
        *raw_files,
        *output_files,
        *vocab_files,
        sample_rate=1.0,
        valid_num_ngs=4,
        test_num_ngs=9,
        is_history_expanding=is_history_expanding,
    )
    train, valid, test = map(read_rows, output_files)

    train_items = defaultdict(list)
    for row in train:
        train_items[row[1]].append(row[2])
    first = 1 if is_history_expanding else -1
    assert train_items == {
        user: items[:-2][first:] for user, items in HISTORIES.items()
    }

    for rows, num_negatives, position in ((valid, 4, -2), (test, 9, -1)):
        positives = check_negatives(rows, num_negatives, CATEGORIES)
        assert [(row[1], row[2], row[5]) for row in positives] == [
            (user, items[position], ",".join(items[:position]))
            for user, items in HISTORIES.items()
        ]

    seen_items = {item for items in HISTORIES.values() for item in items[:-2]}
    expected_keys = [
        set(HISTORIES),
        seen_items | {"default_mid"},
        {CATEGORIES[item] for item in seen_items} | {"default_cat"},
    ]
    for path, keys in zip(vocab_files, expected_keys):
        with open(path, "rb") as f:
            vocab = pickle.load(f)
        assert set(vocab) == keys
        assert sorted(vocab.values()) == list(range(len(keys)))
