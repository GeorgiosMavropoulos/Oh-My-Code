"""
Test suite for vector_store.py module.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import pytest
from unittest.mock import MagicMock, patch
from retrieval.vector_store import VectorStore
from chromadb.errors import ChromaError

def test_validate_arguments_happy_path():
    """Test that valid string arguments pass validation without raising exceptions."""
    VectorStore._validate_arguments("test_string", "another_string")

@pytest.mark.parametrize("invalid_arg", [
    None,
    "",
    "   ",
    123,
    ["list"],
])
def test_validate_arguments_error_path(invalid_arg):
    """Test that invalid arguments raise ValueError."""
    with pytest.raises(ValueError):
        VectorStore._validate_arguments(invalid_arg)

def test_validate_numerical_arguments_happy_path():
    """Test that valid numerical arguments pass validation."""
    VectorStore._validate_numerical_arguments(10, 100, 5)

@pytest.mark.parametrize("invalid_num", [
    None,
    -1,
    float('inf'),
    float('nan'),
    True,
    False,
    "10",
])
def test_validate_numerical_arguments_error_path(invalid_num):
    """Test that invalid numerical arguments raise ValueError or TypeError."""
    with pytest.raises((ValueError, TypeError)):
        VectorStore._validate_numerical_arguments(invalid_num)

@patch("retrieval.vector_store.chromadb.PersistentClient")
def test_generate_chunk_id_happy_path(mock_persistent_client):
    """Test that chunk ID is generated successfully and deterministically."""
    chunk_id1 = VectorStore._generate_chunk_id("doc.txt", 0)
    chunk_id2 = VectorStore._generate_chunk_id("doc.txt", 0)
    assert isinstance(chunk_id1, str)
    assert len(chunk_id1) == 64
    assert chunk_id1 == chunk_id2

@pytest.mark.parametrize("doc_path, chunk_index", [
    ("", 0),
    (None, 0),
    ("doc.txt", -1),
    ("doc.txt", None),
    ("doc.txt", "0"),
])
def test_generate_chunk_id_error_path(doc_path, chunk_index):
    """Test that generate_chunk_id raises error for invalid inputs."""
    with pytest.raises((ValueError, TypeError)):
        VectorStore._generate_chunk_id(doc_path, chunk_index)

@patch("retrieval.vector_store.chromadb.PersistentClient")
@patch("retrieval.vector_store.Embeddings")
@patch("retrieval.vector_store.TextSplitter")
@patch("retrieval.vector_store.Loaders")
@patch("os.path.isfile", return_value=True)
def test_store_in_vector_db_happy_path(mock_isfile, mock_loaders, mock_text_splitter, mock_embeddings, mock_persistent_client):
    """Test storing document in vector db successfully."""
    mock_loader_instance = MagicMock()
    mock_loader_instance.load_documents.return_value = "Sample text content"
    mock_loaders.return_value = mock_loader_instance

    mock_splitter_instance = MagicMock()
    mock_splitter_instance.split_text.return_value = ["Sample text content"]
    mock_text_splitter.return_value = mock_splitter_instance

    mock_emb_instance = MagicMock()
    mock_emb_instance.create_embeddings.return_value = [[0.1, 0.2]]
    mock_embeddings.return_value = mock_emb_instance

    mock_collection = MagicMock()
    mock_client_instance = MagicMock()
    mock_client_instance.get_or_create_collection.return_value = mock_collection
    mock_persistent_client.return_value = mock_client_instance

    store = VectorStore(collection_name="test_col")
    store.store_in_vector_db("dummy_path.txt")
    mock_collection.upsert.assert_called_once()

@patch("retrieval.vector_store.Embeddings")
@patch("retrieval.vector_store.chromadb.PersistentClient")
def test_store_in_vector_db_error_file_not_found(mock_persistent_client, mock_embeddings):
    """Test that store_in_vector_db raises ValueError when file does not exist."""
    with patch("os.path.isfile", return_value=False):
        store = VectorStore(collection_name="test_col")
        with pytest.raises(ValueError, match="does not exist"):
            store.store_in_vector_db("nonexistent.txt")

@patch("retrieval.vector_store.chromadb.PersistentClient")
@patch("retrieval.vector_store.Embeddings")
@patch("retrieval.vector_store.TextSplitter")
@patch("retrieval.vector_store.Loaders")
@patch("os.path.isfile", return_value=True)
def test_retrieve_from_vector_happy_path(mock_isfile, mock_loaders, mock_text_splitter, mock_embeddings, mock_persistent_client):
    """Test retrieving data from vector db successfully."""
    mock_emb_instance = MagicMock()
    mock_emb_instance.create_embeddings.return_value = [[0.1, 0.2]]
    mock_embeddings.return_value = mock_emb_instance

    mock_collection = MagicMock()
    mock_collection.query.return_value = {"documents": [["Retrieved chunk content"]]}
    mock_client_instance = MagicMock()
    mock_client_instance.get_or_create_collection.return_value = mock_collection
    mock_persistent_client.return_value = mock_client_instance

    store = VectorStore(collection_name="test_col")
    result = store.retrieve_from_vector(query="test query", number_results=1)
    assert result == "Retrieved chunk content"
    mock_collection.query.assert_called_once()

@patch("retrieval.vector_store.Embeddings")
@patch("retrieval.vector_store.chromadb.PersistentClient")
def test_retrieve_from_vector_error_invalid_query(mock_persistent_client, mock_embeddings):
    """Test that retrieve_from_vector raises ValueError for invalid query string."""
    store = VectorStore(collection_name="test_col")
    with pytest.raises(ValueError):
        store.retrieve_from_vector(query="", number_results=1)

@patch("retrieval.vector_store.Embeddings")
@patch("retrieval.vector_store.chromadb.PersistentClient")
def test_vector_store_init_chroma_error(mock_persistent_client, mock_embeddings):
    """Test that VectorStore raises ChromaError when chroma client initialization fails."""
    mock_persistent_client.side_effect = Exception("DB error")
    with pytest.raises(ChromaError, match="Cannot initialize chroma client"):
        VectorStore(collection_name="test_col")
