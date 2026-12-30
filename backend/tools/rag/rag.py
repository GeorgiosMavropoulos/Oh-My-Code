"""
LangChain-ready RAG tool for storing documents and retrieving relevant chunks.

This module exposes the `RagTool` class, which glues together the existing
ingestion pipeline:

    Loaders      -> extracts raw text from .pdf / .docx / .txt / .md files
    TextSplitter -> cuts the text into overlapping chunks
    Embeddings   -> converts the chunks (and the query) into vector embeddings

Unlike `VectorStore`, this tool keeps the embedded chunks in process memory
(a plain list of dictionaries) and performs a simple cosine-similarity search,
so it stays lightweight and easy to use inside an agent.

Example:
    rag = RagTool(chunk_size=1000, chunk_overlap=200)
    rag.store_document("docs/notes.md")
    context = rag.retrieve("How does the splitter work?", top_k=3)
"""

import math
from pathlib import Path

from backend.ingestion.embeddings import Embeddings
from backend.ingestion.loaders import Loaders
from backend.ingestion.text_splitter import TextSplitter

# File extensions the underlying `Loaders` class is able to parse.
SUPPORTED_FORMATS = {".pdf", ".docx", ".txt", ".md"}

# Separator used to join retrieved chunks, matching `VectorStore` output format.
CHUNK_SEPARATOR = "\n\n---\n\n"


class RagTool:
    """Store documents as embedded chunks and retrieve the most relevant ones."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        batch_size: int = 100,
    ) -> None:
        """Initialize the RAG tool and its ingestion components.

        Args:
            chunk_size: Maximum number of characters per text chunk (> 0).
            chunk_overlap: Characters shared between consecutive chunks
                (>= 0 and strictly smaller than `chunk_size`).
            batch_size: Maximum chunks sent to the embedding API per request
                (1 to 100).

        Raises:
            TypeError: If any argument is a boolean or not an integer.
            ValueError: If any numeric argument is out of its valid range.
        """
        # Validate everything before building objects: `Embeddings` creates a
        # Gemini client on construction, so we fail fast on bad arguments.
        self._validate_init(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            batch_size=batch_size,
        )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.batch_size = batch_size

        self.loader = Loaders()
        self.splitter = TextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.embeddings = Embeddings(batch_size=batch_size)

        # In-memory store: every entry is one embedded chunk of a document.
        # Shape: {"text": str, "embedding": list[float], "source": str, "chunk_index": int}
        self._store: list[dict] = []

    # ------------------------------------------------------------------ #
    # Validators                                                          #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _validate_init(**kwargs) -> None:
        """Validate the constructor arguments passed as keyword arguments.

        Keyword Args:
            chunk_size (int): Must be an integer greater than zero.
            chunk_overlap (int): Non-negative integer, smaller than chunk_size.
            batch_size (int): Integer between 1 and 100 (Gemini API limit).

        Raises:
            TypeError: If an argument is a boolean or not an integer.
            ValueError: If an argument is outside its allowed range.
        """
        chunk_size = kwargs.get("chunk_size")
        chunk_overlap = kwargs.get("chunk_overlap")
        batch_size = kwargs.get("batch_size")

        # Booleans are subclasses of int in Python, so reject them explicitly.
        for name, value in (
            ("chunk_size", chunk_size),
            ("chunk_overlap", chunk_overlap),
            ("batch_size", batch_size),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer (got {value!r}).")

        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be greater than zero (got {chunk_size}).")
        if chunk_overlap < 0:
            raise ValueError(f"chunk_overlap cannot be negative (got {chunk_overlap}).")
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be smaller than "
                f"chunk_size ({chunk_size})."
            )
        if not (1 <= batch_size <= 100):
            raise ValueError(f"batch_size must be between 1 and 100 (got {batch_size}).")

    @staticmethod
    def _validate_string(value, name: str) -> str:
        """Ensure `value` is a non-empty string and return it stripped.

        Args:
            value: The value to validate.
            name: Argument name used in error messages.

        Returns:
            The stripped string.

        Raises:
            TypeError: If `value` is not a string.
            ValueError: If `value` is empty or whitespace only.
        """
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a string (got {type(value).__name__}).")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{name} cannot be empty.")
        return cleaned

    @staticmethod
    def _validate_positive_int(value, name: str) -> int:
        """Ensure `value` is a positive integer (booleans are rejected).

        Args:
            value: The value to validate.
            name: Argument name used in error messages.

        Returns:
            The validated integer.

        Raises:
            TypeError: If `value` is a boolean or not an integer.
            ValueError: If `value` is smaller than 1.
        """
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer (got {value!r}).")
        if value < 1:
            raise ValueError(f"{name} must be at least 1 (got {value}).")
        return value

    @staticmethod
    def _validate_vectors(vectors, expected_count: int, name: str) -> list[list[float]]:
        """Ensure an embedding result is a list of non-empty numeric vectors.

        Args:
            vectors: The value returned by the embeddings API.
            expected_count: Number of vectors that must be present.
            name: Label used in error messages.

        Returns:
            The validated list of vectors.

        Raises:
            RuntimeError: If the API returned an error string, the wrong number
                of vectors, or malformed vector contents.
        """
        # `Embeddings.create_embeddings` returns a string on API/input failures.
        if isinstance(vectors, str):
            raise RuntimeError(f"{name} embedding failed: {vectors}")
        if not isinstance(vectors, list) or len(vectors) != expected_count:
            raise RuntimeError(
                f"{name} embedding returned an unexpected number of vectors "
                f"(expected {expected_count})."
            )
        for vector in vectors:
            if not isinstance(vector, list) or not vector:
                raise RuntimeError(f"{name} embedding produced an empty vector.")
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vector):
                raise RuntimeError(f"{name} embedding produced non-numeric values.")
        return vectors

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        """Compute the cosine similarity between two equal-length vectors.

        Args:
            a: First embedding vector.
            b: Second embedding vector.

        Returns:
            Similarity score between -1 and 1 (0.0 if a vector has zero norm).

        Raises:
            ValueError: If the vectors have different dimensions.
        """
        if len(a) != len(b):
            raise ValueError(
                f"Cannot compare vectors of different dimensions ({len(a)} vs {len(b)})."
            )
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        # Guard against division by zero for degenerate zero vectors.
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    # ------------------------------------------------------------------ #
    # Public API                                                          #
    # ------------------------------------------------------------------ #

    def store_document(self, document_path: str) -> str:
        """Load, split and embed a document, storing its chunks in memory.

        Re-storing the same path replaces its previous chunks so a document is
        never duplicated in the store.

        Args:
            document_path: Path to a supported file (.pdf, .docx, .txt, .md).

        Returns:
            A confirmation message with the number of chunks stored.

        Raises:
            TypeError: If `document_path` is not a string.
            ValueError: If the path is empty or the file format is unsupported,
                or the document contains no text.
            FileNotFoundError: If the file does not exist.
            RuntimeError: If embedding the chunks fails.
        """
        path = self._validate_string(document_path, "document_path")

        # Validate file existence before touching the loaders.
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        # Reject unsupported extensions early with a clear message.
        suffix = file_path.suffix.lower()
        if suffix not in SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported document format: '{suffix or '<none>'}'. "
                f"Supported formats: {', '.join(sorted(SUPPORTED_FORMATS))}."
            )

        # 1. Extract the raw text from the document.
        text = self.loader.load_documents(document=path)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Document contains no extractable text: {path}")

        # 2. Split the text into overlapping chunks.
        chunks = self.splitter.split_text(text, self.chunk_size, self.chunk_overlap)
        if not chunks:
            raise ValueError(f"Document could not be split into chunks: {path}")

        # 3. Embed the chunks and validate the API response shape.
        vectors = self._validate_vectors(
            self.embeddings.create_embeddings(chunks),
            expected_count=len(chunks),
            name="Document",
        )

        # 4. Replace any previous chunks from the same source, then append.
        self._store = [entry for entry in self._store if entry["source"] != path]
        self._store.extend(
            {
                "text": chunk,
                "embedding": vector,
                "source": path,
                "chunk_index": index,
            }
            for index, (chunk, vector) in enumerate(zip(chunks, vectors))
        )

        return f"Stored {len(chunks)} chunks from '{path}'."

    def retrieve(self, query: str, top_k: int = 3) -> str:
        """Find and return the chunks most similar to a query.

        Args:
            query: Natural-language search query.
            top_k: Maximum number of chunks to return (at least 1).

        Returns:
            The top matching chunks joined by a separator, ordered from most
            to least similar.

        Raises:
            TypeError: If `query` is not a string or `top_k` is not an integer.
            ValueError: If `query` is empty, `top_k` is smaller than 1, no
                documents have been stored, or embedding dimensions mismatch.
            RuntimeError: If embedding the query fails.
        """
        cleaned_query = self._validate_string(query, "query")
        top_k = self._validate_positive_int(top_k, "top_k")

        # Retrieval is meaningless without stored documents.
        if not self._store:
            raise ValueError("No documents stored. Call store_document() first.")

        # Embed the query and validate the returned vector.
        vectors = self._validate_vectors(
            self.embeddings.create_embeddings([cleaned_query]),
            expected_count=1,
            name="Query",
        )
        query_vector = vectors[0]

        # Score every stored chunk by cosine similarity to the query.
        scored = [
            (self._cosine_similarity(query_vector, entry["embedding"]), entry)
            for entry in self._store
        ]

        # Sort by score descending and keep the best `top_k` chunks.
        scored.sort(key=lambda pair: pair[0], reverse=True)
        top_entries = [entry for _, entry in scored[:top_k]]

        return CHUNK_SEPARATOR.join(entry["text"] for entry in top_entries)
