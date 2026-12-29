"""
Unit tests for the `RagTool` RAG tool (backend/tools/rag.py).

Focus: the two public methods `store_document` and `retrieve`.
The Gemini embedding API is mocked out; `Loaders` and `TextSplitter` run for
real against temporary text files so the full ingestion pipeline is exercised.
"""

from unittest.mock import MagicMock, patch

import pytest

from backend.tools.rag.rag import RagTool


def make_tool(**kwargs):
    """Create a RagTool whose Embeddings dependency is mocked."""
    with patch("backend.tools.rag.rag.Embeddings") as mock_embeddings:
        tool = RagTool(**kwargs)
    return tool, mock_embeddings.return_value


def write_doc(tmp_path, name: str, text: str):
    """Write a text file into tmp_path and return its absolute path as a str."""
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


# --------------------------------------------------------------------------- #
# store_document                                                              #
# --------------------------------------------------------------------------- #


def test_store_document_stores_all_chunks(tmp_path):
    """A real .txt file is loaded, split into chunks, embedded and stored."""
    doc = write_doc(tmp_path, "notes.txt", "aaaa bbbb cccc dddd eeee ffff")

    tool, emb = make_tool(chunk_size=10, chunk_overlap=0)
    # One vector per chunk (the tool validates the count matches the chunks).
    emb.create_embeddings.side_effect = lambda chunks: [
        [float(i), 1.0] for i in range(len(chunks))
    ]

    message = tool.store_document(doc)

    assert message.startswith("Stored ")
    assert len(tool._store) == 3
    assert [entry["chunk_index"] for entry in tool._store] == [0, 1, 2]
    assert all(entry["source"] == doc for entry in tool._store)
    assert all(entry["embedding"] == [float(i), 1.0] for i, entry in enumerate(tool._store))
    assert "aaaa" in tool._store[0]["text"]


def test_store_document_replaces_existing_chunks_for_same_source(tmp_path):
    """Re-storing the same document replaces its old chunks instead of duplicating them."""
    doc = write_doc(tmp_path, "notes.txt", "original content")

    tool, emb = make_tool()
    emb.create_embeddings.return_value = [[1.0, 0.0]]
    tool.store_document(doc)
    assert len(tool._store) == 1

    # Simulate the file changing and being stored again.
    with open(doc, "w", encoding="utf-8") as handle:
        handle.write("updated content")
    emb.create_embeddings.return_value = [[0.0, 1.0]]
    tool.store_document(doc)

    assert len(tool._store) == 1
    assert "updated content" in tool._store[0]["text"]


def test_store_document_keeps_distinct_sources(tmp_path):
    """Chunks from different documents coexist in the store."""
    first = write_doc(tmp_path, "first.txt", "first document")
    second = write_doc(tmp_path, "second.txt", "second document")

    tool, emb = make_tool()
    emb.create_embeddings.side_effect = lambda chunks: [[1.0, 0.0] for _ in chunks]

    tool.store_document(first)
    tool.store_document(second)

    assert len(tool._store) == 2
    assert {entry["source"] for entry in tool._store} == {first, second}


@pytest.mark.parametrize("bad_path", [None, 123, ["notes.txt"], True])
def test_store_document_rejects_non_string_path(bad_path):
    """Non-string document paths raise TypeError."""
    tool, _ = make_tool()
    with pytest.raises(TypeError, match="document_path"):
        tool.store_document(bad_path)


@pytest.mark.parametrize("empty_path", ["", "   ", "\n\t"])
def test_store_document_rejects_empty_path(empty_path):
    """Empty or whitespace-only paths raise ValueError."""
    tool, _ = make_tool()
    with pytest.raises(ValueError, match="document_path cannot be empty"):
        tool.store_document(empty_path)


def test_store_document_rejects_missing_file(tmp_path):
    """A path that does not exist raises FileNotFoundError."""
    tool, _ = make_tool()
    with pytest.raises(FileNotFoundError, match="File not found"):
        tool.store_document(str(tmp_path / "missing.txt"))


def test_store_document_rejects_directory(tmp_path):
    """A directory path is not a file and raises FileNotFoundError."""
    tool, _ = make_tool()
    with pytest.raises(FileNotFoundError):
        tool.store_document(str(tmp_path))


@pytest.mark.parametrize("filename", ["script.py", "data.csv", "archive.zip", "no_extension"])
def test_store_document_rejects_unsupported_format(tmp_path, filename):
    """Unsupported extensions raise ValueError before any loading happens."""
    doc = write_doc(tmp_path, filename, "content")
    tool, emb = make_tool()

    with pytest.raises(ValueError, match="Unsupported document format"):
        tool.store_document(doc)
    emb.create_embeddings.assert_not_called()


def test_store_document_rejects_blank_document(tmp_path):
    """A file with only whitespace raises ValueError."""
    doc = write_doc(tmp_path, "blank.txt", "   \n  ")
    tool, _ = make_tool()

    with pytest.raises(ValueError, match="no extractable text"):
        tool.store_document(doc)


def test_store_document_propagates_loader_errors(tmp_path):
    """Errors raised by Loaders.load_documents bubble up unchanged."""
    doc = write_doc(tmp_path, "notes.txt", "content")
    tool, _ = make_tool()

    with patch.object(tool.loader, "load_documents", side_effect=FileNotFoundError("gone")):
        with pytest.raises(FileNotFoundError, match="gone"):
            tool.store_document(doc)


def test_store_document_rejects_empty_split(tmp_path):
    """If the splitter returns no chunks, a ValueError is raised."""
    doc = write_doc(tmp_path, "notes.txt", "content")
    tool, emb = make_tool()

    with patch.object(tool.splitter, "split_text", return_value=[]):
        with pytest.raises(ValueError, match="could not be split"):
            tool.store_document(doc)
    emb.create_embeddings.assert_not_called()


def test_store_document_rejects_embedding_error_string(tmp_path):
    """An embedding API error string returned by Embeddings becomes a RuntimeError."""
    doc = write_doc(tmp_path, "notes.txt", "apple fruit")
    tool, emb = make_tool()
    emb.create_embeddings.return_value = "Temporary error 503"

    with pytest.raises(RuntimeError, match="Document embedding failed"):
        tool.store_document(doc)
    assert tool._store == []


@pytest.mark.parametrize(
    "bad_vectors",
    [
        [],                      # wrong number of vectors
        [[1.0, 0.0], [1.0, 0.0]],  # too many vectors for one chunk
        [[]],                    # empty vector
        [["a", "b"]],            # non-numeric values
        [[True, False]],         # booleans are not valid numbers
        "not a list",            # wrong container type
    ],
)
def test_store_document_rejects_malformed_embeddings(tmp_path, bad_vectors):
    """Malformed embedding API output raises RuntimeError and stores nothing."""
    doc = write_doc(tmp_path, "notes.txt", "apple fruit")
    tool, emb = make_tool()
    emb.create_embeddings.return_value = bad_vectors

    with pytest.raises(RuntimeError, match="embedding"):
        tool.store_document(doc)
    assert tool._store == []


# --------------------------------------------------------------------------- #
# retrieve                                                                    #
# --------------------------------------------------------------------------- #


def _seed_store(tool):
    """Seed the in-memory store with simple hand-built entries."""
    tool._store = [
        {"text": "apple chunk", "embedding": [1.0, 0.0], "source": "a", "chunk_index": 0},
        {"text": "banana chunk", "embedding": [0.0, 1.0], "source": "b", "chunk_index": 0},
        {"text": "cherry chunk", "embedding": [0.7071, 0.7071], "source": "c", "chunk_index": 0},
    ]


def test_retrieve_returns_most_similar_first():
    """The chunk with the highest cosine similarity is returned first."""
    tool, emb = make_tool()
    _seed_store(tool)
    emb.create_embeddings.return_value = [[1.0, 0.0]]  # query matches "apple"

    result = tool.retrieve("apple", top_k=1)
    assert result == "apple chunk"


def test_retrieve_orders_top_k_and_joins_with_separator():
    """top_k limits results and chunks are joined in similarity order."""
    tool, emb = make_tool()
    _seed_store(tool)
    emb.create_embeddings.return_value = [[0.0, 1.0]]  # query matches "banana"

    result = tool.retrieve("banana", top_k=2)

    chunks = result.split("\n\n---\n\n")
    assert chunks == ["banana chunk", "cherry chunk"]


def test_retrieve_top_k_larger_than_store_returns_all():
    """A top_k bigger than the store size simply returns every chunk."""
    tool, emb = make_tool()
    _seed_store(tool)
    emb.create_embeddings.return_value = [[1.0, 0.0]]

    result = tool.retrieve("query", top_k=100)
    assert len(result.split("\n\n---\n\n")) == 3


def test_retrieve_with_empty_store_raises():
    """Retrieval before storing anything raises ValueError."""
    tool, emb = make_tool()
    with pytest.raises(ValueError, match="No documents stored"):
        tool.retrieve("query")
    emb.create_embeddings.assert_not_called()


@pytest.mark.parametrize("bad_query", [None, 123, ["query"], True])
def test_retrieve_rejects_non_string_query(bad_query):
    """Non-string queries raise TypeError."""
    tool, _ = make_tool()
    _seed_store(tool)
    with pytest.raises(TypeError, match="query"):
        tool.retrieve(bad_query)


@pytest.mark.parametrize("empty_query", ["", "   ", "\n"])
def test_retrieve_rejects_empty_query(empty_query):
    """Empty or whitespace-only queries raise ValueError."""
    tool, _ = make_tool()
    _seed_store(tool)
    with pytest.raises(ValueError, match="query cannot be empty"):
        tool.retrieve(empty_query)


@pytest.mark.parametrize("bad_top_k", [True, False, "3", 1.5, None, [1]])
def test_retrieve_rejects_non_integer_top_k(bad_top_k):
    """Booleans and non-integers for top_k raise TypeError."""
    tool, _ = make_tool()
    _seed_store(tool)
    with pytest.raises(TypeError, match="top_k"):
        tool.retrieve("query", top_k=bad_top_k)


@pytest.mark.parametrize("small_top_k", [0, -1, -100])
def test_retrieve_rejects_non_positive_top_k(small_top_k):
    """top_k smaller than 1 raises ValueError."""
    tool, _ = make_tool()
    _seed_store(tool)
    with pytest.raises(ValueError, match="top_k must be at least 1"):
        tool.retrieve("query", top_k=small_top_k)


def test_retrieve_rejects_embedding_error_string():
    """An embedding API error string during retrieval becomes a RuntimeError."""
    tool, emb = make_tool()
    _seed_store(tool)
    emb.create_embeddings.return_value = "Temporary error 500"

    with pytest.raises(RuntimeError, match="Query embedding failed"):
        tool.retrieve("query")


@pytest.mark.parametrize(
    "bad_vectors",
    [
        [],                 # no vectors returned
        [[1.0, 0.0], [1.0, 0.0]],  # more than one vector for a single query
        [[]],               # empty vector
        [["a", "b"]],       # non-numeric values
    ],
)
def test_retrieve_rejects_malformed_query_embeddings(bad_vectors):
    """Malformed query embedding output raises RuntimeError."""
    tool, emb = make_tool()
    _seed_store(tool)
    emb.create_embeddings.return_value = bad_vectors

    with pytest.raises(RuntimeError, match="Query embedding"):
        tool.retrieve("query")


def test_retrieve_rejects_dimension_mismatch():
    """A query vector whose dimension differs from stored vectors raises ValueError."""
    tool, emb = make_tool()
    _seed_store(tool)
    emb.create_embeddings.return_value = [[1.0, 0.0, 0.0]]

    with pytest.raises(ValueError, match="different dimensions"):
        tool.retrieve("query")


def test_retrieve_end_to_end_from_stored_documents(tmp_path):
    """store_document -> retrieve works together using the real pipeline."""
    apple = write_doc(tmp_path, "apple.txt", "apple fruit")
    banana = write_doc(tmp_path, "banana.txt", "banana fruit")

    tool, emb = make_tool()

    def fake_embed(chunks):
        vectors = []
        for chunk in chunks:
            if "apple" in chunk:
                vectors.append([1.0, 0.0])
            elif "banana" in chunk:
                vectors.append([0.0, 1.0])
            else:  # the query text itself
                vectors.append([1.0, 0.0])
        return vectors

    emb.create_embeddings.side_effect = fake_embed
    tool.store_document(apple)
    tool.store_document(banana)

    assert tool.retrieve("apple", top_k=1) == "apple fruit"
