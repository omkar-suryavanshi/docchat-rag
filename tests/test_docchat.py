from docchat.ingest import chunk_words, clean
from docchat.retrieval import BM25, rrf, tokenize


def test_chunks_overlap_and_cover_text():
    words = [f"w{i}" for i in range(500)]
    chunks = chunk_words(" ".join(words), size=100, overlap=20)
    assert chunks[0].split()[-20:] == chunks[1].split()[:20]          # overlap kept
    assert set(" ".join(chunks).split()) == set(words)                 # nothing lost


def test_short_text_is_one_chunk():
    assert chunk_words("just a few words", size=100, overlap=20) == ["just a few words"]


def test_clean_joins_hyphenated_words():
    assert clean("machine learn-\ning   is fun") == "machine learning is fun"


def test_bm25_ranks_matching_doc_first():
    docs = ["the cat sat on the mat", "dogs chase cats in the park", "stock prices rose today"]
    scores = BM25(docs).scores("stock prices")
    assert scores.argmax() == 2


def test_tokenize_drops_stopwords():
    assert tokenize("What is the Capital of France?") == ["capital", "france"]


def test_rrf_rewards_agreement():
    # doc 7 is 2nd in both lists, docs 1 and 9 are 1st in only one -> 7 should win
    assert rrf([[1, 7, 3], [9, 7, 4]])[0] == 7
