"""Tes pembacaan CSV unggahan (regresi bug pandas 3 dan deteksi pemisah)."""
import pandas as pd
import pytest

from app.csv_utils import read_csv_safe, text_columns


@pytest.mark.parametrize("raw,n,col", [
    (b"Customer Review,Emotion\nbagus,Happy\nkecewa,Sadness\n", 2, "Customer Review"),
    (b"Customer Review;Emotion\nbagus;Happy\nkecewa;Sadness\n", 2, "Customer Review"),
    (b"ulasan\nbarang bagus\nkecewa\n", 2, "ulasan"),
    (b"id\tulasan\n1\tbagus\n2\tkecewa\n", 2, "ulasan"),
])
def test_valid_csv(raw, n, col):
    df = read_csv_safe(raw)
    assert len(df) == n and col in text_columns(df)


def test_numeric_only_has_no_text_column():
    assert text_columns(read_csv_safe(b"a,b\n1,2\n")) == []


@pytest.mark.parametrize("raw", [b"", bytes(range(256)) * 4])
def test_invalid_csv_raises(raw):
    with pytest.raises(Exception):
        read_csv_safe(raw)
