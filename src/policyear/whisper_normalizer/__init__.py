"""Vendored from the openai-whisper 20250625 sdist on PyPI (whisper/normalizers: basic.py, english.py,
english.json), MIT licence, Copyright (c) 2022 OpenAI. The three files are copied here unchanged apart
from a licence header on the two .py files and relative imports; english.json must stay byte-identical
(sha256 6607f948be9824d2e1b2fa2223cd94c06c45afa4e05ea0e3d5e1f2bdffde2465)."""

from .english import EnglishTextNormalizer

__all__ = ["EnglishTextNormalizer"]
