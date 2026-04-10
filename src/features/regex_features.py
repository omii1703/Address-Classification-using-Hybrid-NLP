"""
src.features.regex_features
=============================
Structural pattern extraction from address strings.

Extracts 30 regex-based indicator features + 5 statistical features
= 35-dimensional feature vector per address.

Key public API:
    RegexFeatureExtractor.transform(texts: list[str]) -> np.ndarray  (N, 35)
"""

import logging
import re
from typing import Optional, List

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pattern definitions  (30 binary indicator patterns - EXPANDED)
# ---------------------------------------------------------------------------
REGEX_PATTERNS: List[tuple[str, str]] = [
    # --- Flat / Apartment indicators (5 features) ---
    ("flat_keyword",    r"\b(flat|fl|apartment|apt|appt|unit|residence|residency)\b"),
    ("floor_number",    r"\b(floor|flr|storey|story)\s*\d+\b|\d+(st|nd|rd|th)\s*(floor|flr)"),
    ("wing_block",      r"\b(wing|block|blk|tower|sector|phase|stage)\s*[a-z0-9]+"),
    ("room_number",     r"\b(room|rm|rn|suite|ste)\s*\d+"),
    ("housing_society", r"\b(society|chs|coop|cooperative|housing|apartments|complex|enclave)\b"),

    # --- Land / Plot indicators (6 features) ---
    ("plot_keyword",    r"\b(plot|plt|land\s*parcel|parcel|khasra|gata|dag|mouza|survey\s*no)\b"),
    ("survey_number",   r"\b(survey|svy|surv|rs\s*no|rs\.no|plot\s*no|plot\.no)\b"),
    ("agricultural",    r"\b(agricultural|agri|farm|khet|field|cultivat|orchard|plantation)\b"),
    ("village_gram",    r"\b(village|gram|panchayat|tehsil|taluka|mandal|district|dist)\b"),
    ("land_area_unit",  r"\b(acre|hectare|bigha|guntha|gunta|cent|marla|kanal|sq\.?\s*yards?|sq\.?\s*ft)\b"),
    ("landmark_near",   r"\b(near|opp|opposite|beside|behind|adjacent|next\s*to)\b"),

    # --- Commercial indicators (5 features) ---
    ("commercial_kw",   r"\b(shop|showroom|office|commercial|biz|business|mall|plaza|market|bazar)\b"),
    ("industrial_kw",   r"\b(factory|warehouse|godown|industrial|estate|depot|shed|manufacturing)\b"),
    ("retail_kw",       r"\b(store|outlet|retail|franchise|brand|dealer|distributor)\b"),
    ("basement_kw",     r"\b(basement|bsmt|cellar|lower\s*ground|lg|ug)\b"),
    ("floor_commercial",r"\b(ground\s*floor|first\s*floor)\s*(shop|office|commercial)\b"),

    # --- House / Residential indicators (4 features) ---
    ("house_keyword",   r"\b(house|bungalow|villa|independent|detached|duplex|rowhouse|townhouse|cottage|hut|home)\b"),
    ("residential_kw",  r"\b(residential|colony|layout|nagar|heights|garden|park|valley|greens)\b"),
    ("road_street",     r"\b(road|rd|street|st|lane|ln|drive|dr|avenue|ave|boulevard|blvd|way|path)\b"),
    ("house_number",    r"\b(house\s*no|h\.no|door\s*no|d\.no)\s*\d+"),

    # --- Structural / Numeric patterns (6 features) ---
    ("has_number",      r"\b\d+\b"),
    ("has_floor_alpha", r"\b(ground|first|second|third|fourth|fifth|mezzanine|upper|lower)\s*(floor|flr|ground)\b"),
    ("pincode_zip",     r"\b\d{6}\b|\b\d{5}(-\d{4})?\b"),  # Indian or US zip
    ("phone_pattern",   r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b|\b\d{5}[-.]?\d{5}\b"),  # Phone numbers
    ("email_pattern",   r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
    ("url_pattern",     r"http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+"),

    # --- Geographic indicators (4 features) ---
    ("city_tier1",      r"\b(mumbai|delhi|bangalore|hyderabad|ahmedabad|chennai|kolkata|surat|pune|jaipur|lucknow|kanpur|nagpur|indore|thane|bhopal|visakhapatnam|pimpri|patna|vadodara|ghaziabad|ludhiana|agra|nashik|faridabad|meerut|rajkot|varanasi|srinagar|dhanbad|amritsar)\b"),
    ("state_code",      r"\b(mh|dl|up|gj|rj|wb|tn|ka|ap|tg|kl|mp|hr|pb|br|or|jh|ct|ua|hp|jk|as|ml|mn|mz|nl|sk|tr|an|ch|dn|dd|ld|py)\b"),
    ("directional",     r"\b(north|south|east|west|n|s|e|w|ne|nw|se|sw|central)\b"),
    ("metro_station",   r"\b(metro|station|stn|junction|jn|bus\s*stop|depot)\b"),
]

# Verify count (30 patterns)
assert len(REGEX_PATTERNS) == 30, f"Expected exactly 30 regex patterns, got {len(REGEX_PATTERNS)}."

# Pre-compile all patterns
_COMPILED_PATTERNS: List[tuple[str, re.Pattern]] = [
    (name, re.compile(pattern, re.IGNORECASE))
    for name, pattern in REGEX_PATTERNS
]


# ---------------------------------------------------------------------------
# Statistical feature helpers (5 features - ENHANCED)
# ---------------------------------------------------------------------------

def _stat_features(text: str) -> List[float]:
    """
    Compute 5 statistical features from a text string:
      0. Normalized text length (chars / 300, capped at 1) - INCREASED from 200
      1. Token count / 30 (capped at 1) - INCREASED from 20
      2. Digit ratio (fraction of characters that are digits)
      3. Unique token ratio (vocabulary richness)
      4. Has any digit (binary 0/1)
      5. Average word length (NEW)
      6. Comma count / 5 (capped at 1) (NEW)
      7. Uppercase ratio (NEW)
    """
    if not text:
        return [0.0] * 8  # UPDATED: 8 stats features now

    length = len(text)
    tokens = text.split()
    n_tokens = len(tokens)
    digits = sum(c.isdigit() for c in text)
    uppercase = sum(c.isupper() for c in text)
    commas = text.count(',')

    # Original 5 stats (normalized differently)
    normalized_length = min(length / 300.0, 1.0)  # Increased denominator for longer addresses
    normalized_tokens = min(n_tokens / 30.0, 1.0)  # Increased for more tokens
    digit_ratio = digits / max(length, 1)
    unique_ratio = len(set(t.lower() for t in tokens)) / max(n_tokens, 1)
    has_digit = 1.0 if digits > 0 else 0.0
    
    # NEW: 3 additional statistical features
    avg_word_length = np.mean([len(t) for t in tokens]) if tokens else 0.0
    comma_ratio = min(commas / 5.0, 1.0)  # Normalized comma count
    uppercase_ratio = uppercase / max(length, 1)
    
    # Normalize avg_word_length to 0-1 range (typical 3-15 chars)
    normalized_avg_word = min(avg_word_length / 15.0, 1.0)

    return [
        normalized_length, 
        normalized_tokens, 
        digit_ratio, 
        unique_ratio, 
        has_digit,
        normalized_avg_word,  # NEW
        comma_ratio,            # NEW
        uppercase_ratio,        # NEW
    ]


# ---------------------------------------------------------------------------
# Main extractor class
# ---------------------------------------------------------------------------

class RegexFeatureExtractor:
    """
    Extracts a 35-dimensional hand-crafted feature vector per address:
      - 30 binary indicators from regex patterns (EXPANDED from 15)
      - 8 statistical / structural features (EXPANDED from 5)

    These features capture structural cues that embeddings may miss,
    such as the presence of specific keywords or numeric patterns.
    """

    FEATURE_DIM = 38  # 30 patterns + 8 stats
    FEATURE_NAMES: List[str] = (
        [name for name, _ in REGEX_PATTERNS]
        + ["stat_norm_length", "stat_norm_tokens", "stat_digit_ratio",
           "stat_unique_ratio", "stat_has_digit", "stat_avg_word_len",
           "stat_comma_ratio", "stat_uppercase_ratio"]
    )

    def __init__(self) -> None:
        logger.info(
            "RegexFeatureExtractor initialized with %d patterns + %d stat features = %d total.",
            len(REGEX_PATTERNS), 8, self.FEATURE_DIM,
        )

    def transform(self, texts: List[str]) -> np.ndarray:
        """
        Compute feature matrix for a list of address strings.

        Parameters
        ----------
        texts : list[str]
            Cleaned address strings.

        Returns
        -------
        np.ndarray, shape (N, 38)
            Feature matrix (float32).
        """
        if not texts:
            return np.zeros((0, self.FEATURE_DIM), dtype=np.float32)

        rows = [self._extract_single(text) for text in texts]
        matrix = np.array(rows, dtype=np.float32)
        logger.info("Regex feature matrix shape: %s", matrix.shape)
        
        # Log feature density (how many features are active)
        active_features = (matrix > 0).sum(axis=1).mean()
        logger.info("Average active features per sample: %.1f / %d", 
                    active_features, self.FEATURE_DIM)
        
        return matrix

    def get_feature_names(self) -> List[str]:
        """Return the ordered list of feature name strings."""
        return self.FEATURE_NAMES.copy()

    def get_dimension(self) -> int:
        """Return 38 (30 indicators + 8 statistical)."""
        return self.FEATURE_DIM

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _extract_single(self, text: str) -> List[float]:
        """Extract all 38 features for one address string."""
        # 30 binary regex indicators
        binary_features = [
            1.0 if pattern.search(text) else 0.0
            for _, pattern in _COMPILED_PATTERNS
        ]
        # 8 statistical features
        stat_feats = _stat_features(text)
        return binary_features + stat_feats