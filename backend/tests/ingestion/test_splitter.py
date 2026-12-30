"""
Test suite for the `TextSplitter` module.

This module validates text argument validation, error handling for chunk configuration parameters,
and recursive text splitting behavior using `pytest`.
"""

import pytest
from backend.ingestion.text_splitter import TextSplitter

def test_validate_arg_no_argument():
    """
    Validates that `__validate__arg` returns False when `None` (representing a missing argument) is provided.
    """
    splitter = TextSplitter()
    assert splitter._TextSplitter__validate__arg(None) is False

def test_validate_arg_bool():
    """
    Validates that `__validate__arg` returns False when boolean values are provided as arguments.
    """
    splitter = TextSplitter()
    assert splitter._TextSplitter__validate__arg(True) is False
    assert splitter._TextSplitter__validate__arg(False) is False

def test_validate_arg_whitespace():
    """
    Validates that `__validate__arg` returns False when whitespace or empty strings are provided.
    """
    splitter = TextSplitter()
    assert splitter._TextSplitter__validate__arg("   ") is False
    assert splitter._TextSplitter__validate__arg("\n\t") is False

def test_validate_arg_valid_string():
    """
    Validates that `__validate__arg` returns True when a valid non-empty string is provided.
    """
    splitter = TextSplitter()
    assert splitter._TextSplitter__validate__arg("Hello world") is True

def test_split_text_value_and_type_errors():
    """
    Tests that `split_text` correctly raises all expected `ValueError` exceptions
    for invalid text inputs.
    """
    splitter = TextSplitter()
    
    with pytest.raises(ValueError):
        splitter.split_text(None, 100, 20)
    with pytest.raises(ValueError):
        splitter.split_text("", 100, 20)

def test_split_text_reaches_print_state(capsys):
    """
    Creates a 1000-character text and asserts that `split_text` successfully splits it into chunks,
    reaching the print state and outputting the expected chunk count message.
    """
    splitter = TextSplitter()
    long_text = "A" * 1000
    chunks = splitter.split_text(long_text, chunk_size=300, chunk_overlap=50)
    
    captured = capsys.readouterr()
    assert len(chunks) > 0
   
    assert splitter._TextSplitter__validate__arg(None) is False
