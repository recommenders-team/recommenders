# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.


import pytest
import scipy
import pandas as pd
from unittest import mock

from recommenders.models.tfidf.tfidf_utils import TfidfRecommender

CLEAN_COL = "cleaned_text"
K = 2


@pytest.fixture(scope="module")
def df():
    mock_text = {
        "cord_uid": ["ej795nks", "9mzs5dl4", "u7lz3spe"],
        "doi": ["10.1289/ehp.7117", "10.1289/ehp.7491", "10.1371/journal.pmed.0030149"],
        "title": [
            "Understanding the Spatial Clustering of",
            "The Application of the Haddon Matrix to",
            "Cynomolgus Macaque as an Animal Model for",
        ],
        "authors": [
            "Lai, P.C.; Wong, C.M.; Hedley, A.J.; Lo,",
            "Barnett, Daniel J.; Balicer, Ran D.;",
            "Lawler, James V; Endy, Timothy P; Hensley,",
        ],
        "journal": ["Environ Health Perspect", "Environ Health Perspect", "PLoS Med"],
        "abstract": [
            "We applied cartographic and geostatistical met",
            "State and local health departments continue to",
            "BACKGROUND: The emergence of severe acute resp.",
        ],
        "publish_time": ["2004-07-27", "2005-02-02", "2006-04-18"],
        "url": [
            "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11",
            "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12",
            "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC13",
        ],
        "full_text": [
            "Since the emergence and rapid spread of the e...",
            "sudden fever and dry cough, along with chills",
            "The emergence of severe acute respiratory syndrome (SARS)",
        ],
    }
    return pd.DataFrame(mock_text)


@pytest.fixture(scope="module")
def model():
    return TfidfRecommender(id_col="cord_uid", tokenization_method="scibert")


@pytest.fixture(scope="module")
def df_clean(model, df):
    return model.clean_dataframe(df, ["abstract", "full_text"], new_col_name=CLEAN_COL)


@pytest.fixture(scope="module")
def model_fit(model, df_clean):
    model_fit = TfidfRecommender(id_col="cord_uid", tokenization_method="scibert")
    tf, vectors_tokenized = model_fit.tokenize_text(df_clean)
    model_fit.fit(tf, vectors_tokenized)

    return model_fit


def test_init(model):
    assert model.id_col == "cord_uid"
    assert model.tokenization_method == "scibert"


def test_clean_dataframe(model, df):
    df_clean = model.clean_dataframe(
        df, ["abstract", "full_text"], new_col_name=CLEAN_COL
    )

    isalphanumeric = list()
    for idx, _ in df_clean.iterrows():
        s1 = str(df_clean[CLEAN_COL][idx])
        isalphanumeric.append(s1.replace(" ", "").isalnum())

    assert False not in isalphanumeric


def test_tokenize_text(model, df_clean):
    _, vectors_tokenized = model.tokenize_text(df_clean)
    assert True not in list(df_clean[CLEAN_COL] == vectors_tokenized)


def test_fit(model, df_clean):
    tf, vectors_tokenized = model.tokenize_text(df_clean)
    model.fit(tf, vectors_tokenized)
    assert type(model.tfidf_matrix) == scipy.sparse.csr.csr_matrix


def test_get_tokens(model_fit):
    tokens = model_fit.get_tokens()
    assert type(tokens) == dict
    assert type(list(tokens.keys())[0]) == str


def test_get_stop_words(model_fit):
    stop_words = model_fit.get_stop_words()
    assert type(list(stop_words)[0]) == str


def test_recommend_top_k_items(model_fit, df_clean):
    top_k_recommendations = model_fit.recommend_top_k_items(df_clean, k=K)
    assert len(top_k_recommendations) > len(df_clean)


def test_get_top_k_recommendations(model_fit, df_clean):
    # Populate recommendations here so this test also passes alone or with --forked.
    model_fit.recommend_top_k_items(df_clean, k=K)
    query_id = "ej795nks"
    displayed_top_k = model_fit.get_top_k_recommendations(df_clean, query_id=query_id)
    assert len(displayed_top_k.data) == K


def test_recommend_top_k_items_excludes_self_on_tied_similarity():
    df_clean = pd.DataFrame(
        {
            "itemID": ["A", "B", "C", "D"],
            CLEAN_COL: [
                "apple banana cherry",
                "apple banana cherry",
                "dog cat bird",
                "fish shark whale",
            ],
        }
    )
    recommender = TfidfRecommender(id_col="itemID", tokenization_method="none")
    tf, vectors_tokenized = recommender.tokenize_text(df_clean, text_col=CLEAN_COL)
    recommender.fit(tf, vectors_tokenized)

    recommendations = recommender.recommend_top_k_items(df_clean, k=2)

    self_recommended = recommendations[
        recommendations["itemID"] == recommendations["rec_itemID"]
    ]
    assert len(self_recommended) == 0

    b_top = recommendations[
        (recommendations["itemID"] == "B") & (recommendations["rec_rank"] == 1)
    ]
    assert list(b_top["rec_itemID"]) == ["A"]
    assert b_top["rec_score"].iloc[0] == pytest.approx(1.0)


def test_get_top_k_recommendations_scalar_index():
    # Regression test for #2353: get_top_k_recommendations must not raise on
    # NumPy >= 2 ("only 0-dimensional arrays can be converted to Python
    # scalars"). top_k_recommendations is set directly so the metadata lookup
    # path is exercised without fitting a model.
    recommender = TfidfRecommender(id_col="cord_uid", tokenization_method="none")
    recommender.top_k_recommendations = pd.DataFrame(
        {
            "cord_uid": ["q", "q"],
            "rec_cord_uid": ["9mzs5dl4", "u7lz3spe"],
            "rec_rank": [1, 2],
            "rec_score": [0.9, 0.8],
        }
    )
    metadata = pd.DataFrame(
        {
            "cord_uid": ["q", "9mzs5dl4", "u7lz3spe"],
            "title": ["Query", "Second", "Third"],
        }
    )
    result = recommender.get_top_k_recommendations(
        metadata, query_id="q", verbose=False
    )
    assert list(result["title"]) == ["Second", "Third"]


@pytest.mark.parametrize("url_col", ["url", "URL"])
@pytest.mark.parametrize("cols_to_keep", [[], ["title"], ["title", "url"]])
def test_get_top_k_recommendations_with_url(url_col, cols_to_keep):
    ids = [str(i) for i in range(9)]
    recommender = TfidfRecommender(id_col="cord_uid", tokenization_method="none")
    recommender.top_k_recommendations = pd.DataFrame(
        {
            "cord_uid": ["0"] * 8,
            "rec_cord_uid": ids[1:],
            "rec_rank": range(1, 9),
            "rec_score": [1 - 0.1 * i for i in range(8)],
        }
    )
    metadata = pd.DataFrame(
        {
            "cord_uid": ids,
            "title": [f"title {i}" for i in ids],
            url_col: [f"http://example.com/{i}" for i in ids],
        }
    )
    cols_to_keep = [url_col if col == "url" else col for col in cols_to_keep]
    original_cols = list(cols_to_keep)

    for _ in range(2):
        result = recommender.get_top_k_recommendations(metadata, "0", cols_to_keep)
        df = result.data
        assert list(df["title"]) == [f"title {i}" for i in ids[1:]]
        assert cols_to_keep == original_cols
        if original_cols:
            assert list(df.columns) == ["rank", "similarity_score"] + original_cols
        has_link = '<a href="http://example.com/8">' in result.to_html()
        assert has_link == (url_col in df.columns)


@pytest.mark.parametrize("tokenization_method", ["bert", "scibert"])
@pytest.mark.parametrize("index", [[2, 5], [1, 0], ["a", "b"]])
def test_tokenize_text_with_any_index(tokenization_method, index):
    df_clean = pd.DataFrame({CLEAN_COL: ["first text", "second text"]}, index=index)
    model = TfidfRecommender(id_col="cord_uid", tokenization_method=tokenization_method)
    with mock.patch("recommenders.models.tfidf.tfidf_utils.BertTokenizer") as tokenizer:
        tokenizer.from_pretrained.return_value.tokenize = lambda text: [
            token.upper() for token in text.split()
        ]
        _, vectors_tokenized = model.tokenize_text(df_clean)

    expected = pd.Series(["FIRST TEXT", "SECOND TEXT"], index=index, name=CLEAN_COL)
    pd.testing.assert_series_equal(vectors_tokenized, expected)
