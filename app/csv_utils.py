"""Utilitas membaca CSV unggahan pengguna (dipisah agar bisa dites)."""
import csv
import io

import pandas as pd


def read_csv_safe(raw: bytes) -> pd.DataFrame:
    """Baca CSV dengan pemisah , ; tab atau | (deteksi dibatasi agar huruf tidak dianggap pemisah)."""
    sample = raw[:20000].decode("utf-8")
    try:
        sep = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    return pd.read_csv(io.BytesIO(raw), sep=sep, encoding="utf-8")


def text_columns(df: pd.DataFrame) -> list[str]:
    """Kolom bertipe teks; kompatibel pandas 2 (object) dan pandas 3 (str)."""
    return [c for c in df.columns if pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object]
