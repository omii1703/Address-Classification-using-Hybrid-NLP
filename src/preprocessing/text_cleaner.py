"""
src.preprocessing.text_cleaner
================================
Text normalization engine for address strings.

Key public API:
    TextCleaner.clean_address(text: str) -> str
"""

import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Abbreviation expansion maps
# ---------------------------------------------------------------------------
ABBREVIATION_MAP: dict[str, str] = {
    # Flat / apartment
    r"\bfl\b": "flat",
    r"\bapt\b": "apartment",
    r"\bappt\b": "apartment",
    r"\bflat no\b": "flat number",
    r"\bf/n\b": "flat number",
    # roads / streets
    r"\brd\b": "road",
    r"\bst\b": "street",
    r"\bave\b": "avenue",
    r"\bav\b": "avenue",
    r"\blane\b": "lane",
    r"\bblvd\b": "boulevard",
    r"\bdr\b": "drive",
    r"\bcres\b": "crescent",
    r"\bpl\b": "place",
    r"\bct\b": "court",
    r"\bln\b": "lane",
    # building / floor
    r"\bbldg\b": "building",
    r"\bblk\b": "block",
    r"\bflr\b": "floor",
    r"\bgnd\b": "ground",
    r"\bmz\b": "mezzanine",
    # commercial
    r"\bcomm\b": "commercial",
    r"\bshop\b": "shop",
    r"\bunit\b": "unit",
    r"\bplot\b": "plot",
    r"\bsvy\b": "survey",
    r"\bsurv\b": "survey",
    r"\bno\b": "number",
    r"\bnh\b": "national highway",
    r"\bsh\b": "state highway",
    # compass
    r"\bn\b": "north",
    r"\bs\b": "south",
    r"\be\b": "east",
    r"\bw\b": "west",
}

# Ordinal word form mappings (e.g. "1st" -> "first")
ORDINAL_MAP: dict[str, str] = {
    "1st": "first",
    "2nd": "second",
    "3rd": "third",
    "4th": "fourth",
    "5th": "fifth",
    "6th": "sixth",
    "7th": "seventh",
    "8th": "eighth",
    "9th": "ninth",
    "10th": "tenth",
    "11th": "eleventh",
    "12th": "twelfth",
    "13th": "thirteenth",
    "14th": "fourteenth",
    "15th": "fifteenth",
    "20th": "twentieth",
}

# Characters / patterns to strip
_PUNCT_RE = re.compile(r"[^\w\s]")
_MULTI_SPACE_RE = re.compile(r"\s{2,}")


class TextCleaner:
    """
    Normalizes raw address strings for downstream ML pipelines.

    Parameters
    ----------
    lowercase : bool
        Convert text to lowercase before processing. Default True.
    remove_punctuation : bool
        Strip non-alphanumeric/whitespace characters. Default True.
    expand_abbreviations : bool
        Replace known abbreviations with full forms. Default True.
    normalize_ordinals : bool
        Replace ordinal suffixes (1st→first, etc.). Default True.
    strip_extra_whitespace : bool
        Collapse multiple spaces to single space. Default True.
    """

    def __init__(
        self,
        lowercase: bool = True,
        remove_punctuation: bool = True,
        expand_abbreviations: bool = True,
        normalize_ordinals: bool = True,
        strip_extra_whitespace: bool = True,
    ) -> None:
        self.lowercase = lowercase
        self.remove_punctuation = remove_punctuation
        self.expand_abbreviations = expand_abbreviations
        self.normalize_ordinals = normalize_ordinals
        self.strip_extra_whitespace = strip_extra_whitespace

        # Pre-compile abbreviation patterns for efficiency
        self._abbr_patterns = [
            (re.compile(pattern, re.IGNORECASE), replacement)
            for pattern, replacement in ABBREVIATION_MAP.items()
        ]
        logger.debug("TextCleaner initialized.")

    def clean_address(self, text: Optional[str]) -> str:
        """
        Apply the full normalization pipeline to a single address string.

        Parameters
        ----------
        text : str or None
            Raw address string.

        Returns
        -------
        str
            Normalized address string.
        """
        if not text or not isinstance(text, str):
            return ""

        # 1. Lower-case
        if self.lowercase:
            text = text.lower()

        # 2. Expand abbreviations
        if self.expand_abbreviations:
            text = self._expand_abbreviations(text)

        # 3. Normalize ordinals
        if self.normalize_ordinals:
            text = self._normalize_ordinals(text)

        # 4. Remove punctuation
        if self.remove_punctuation:
            text = _PUNCT_RE.sub(" ", text)

        # 5. Collapse whitespace
        if self.strip_extra_whitespace:
            text = _MULTI_SPACE_RE.sub(" ", text).strip()

        return text

    def _expand_abbreviations(self, text: str) -> str:
        """Replace abbreviations using pre-compiled regex patterns."""
        for pattern, replacement in self._abbr_patterns:
            text = pattern.sub(replacement, text)
        return text

    def _normalize_ordinals(self, text: str) -> str:
        """
        Replace ordinal suffixes with their word equivalents.
        E.g. '1st' -> 'first', '3rd' -> 'third'.
        """
        for ordinal, word in ORDINAL_MAP.items():
            text = re.sub(
                rf"\b{re.escape(ordinal)}\b", word, text, flags=re.IGNORECASE
            )
        return text

    def clean_series(self, series) -> list[str]:
        """
        Apply clean_address to a pandas Series or list of strings.

        Parameters
        ----------
        series : pandas.Series or list[str]
            Collection of raw address strings.

        Returns
        -------
        list[str]
            List of cleaned address strings.
        """
        return [self.clean_address(addr) for addr in series]
