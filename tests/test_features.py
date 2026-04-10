"""
tests/test_features.py
=======================
Unit tests for feature extraction components.

Tests validate that:
  - RegexFeatureExtractor correctly identifies flat/apartment indicators
  - RegexFeatureExtractor correctly identifies land/plot indicators
  - RegexFeatureExtractor correctly identifies commercial indicators
  - Statistical features are within expected bounds
  - Feature matrix dimensions are correct
  - TextCleaner normalizes text correctly
  - Edge cases (empty strings, None) are handled gracefully

Run with:
    pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.regex_features import RegexFeatureExtractor, REGEX_PATTERNS
from src.preprocessing.text_cleaner import TextCleaner


# ===========================================================================
# Fixtures
# ===========================================================================


@pytest.fixture(scope="module")
def extractor() -> RegexFeatureExtractor:
    return RegexFeatureExtractor()


@pytest.fixture(scope="module")
def cleaner() -> TextCleaner:
    return TextCleaner()


# ---------------------------------------------------------------------------
# Helper: feature index by name
# ---------------------------------------------------------------------------

def _feat_idx(name: str) -> int:
    """Return the column index of a named feature."""
    names = RegexFeatureExtractor.FEATURE_NAMES
    if name not in names:
        raise KeyError(f"Feature '{name}' not in {names}")
    return names.index(name)


# ===========================================================================
# 1. Dimension tests
# ===========================================================================


class TestDimensions:
    def test_feature_dim_constant(self):
        assert RegexFeatureExtractor.FEATURE_DIM == 20

    def test_feature_names_count(self):
        assert len(RegexFeatureExtractor.FEATURE_NAMES) == 20

    def test_pattern_count(self):
        assert len(REGEX_PATTERNS) == 15

    def test_transform_shape_single(self, extractor):
        feats = extractor.transform(["flat 101 wing a"])
        assert feats.shape == (1, 20)

    def test_transform_shape_batch(self, extractor):
        texts = ["flat 101", "plot no 25", "office building"]
        feats = extractor.transform(texts)
        assert feats.shape == (3, 20)

    def test_output_dtype(self, extractor):
        feats = extractor.transform(["test address"])
        assert feats.dtype == np.float32

    def test_get_dimension(self, extractor):
        assert extractor.get_dimension() == 20

    def test_get_feature_names_length(self, extractor):
        assert len(extractor.get_feature_names()) == 20


# ===========================================================================
# 2. Flat / Apartment keyword detection
# ===========================================================================


class TestFlatKeywords:
    """Validate that flat/apartment indicators are correctly detected."""

    @pytest.mark.parametrize("address", [
        "flat 101 sector 5",
        "apartment 2b andheri east",
        "apt number 45 wing c",
        "unit 301 tower b",
        "fl 12 housing society",
    ])
    def test_flat_keyword_detected(self, extractor, address):
        feats = extractor.transform([address])
        idx = _feat_idx("flat_keyword")
        assert feats[0, idx] == 1.0, (
            f"Expected 'flat_keyword'=1 for: '{address}'"
        )

    @pytest.mark.parametrize("address", [
        "survey number 45 village thane",
        "plot no 12 khasra 34",
        "agricultural land kokan",
        "shop number 10 commercial complex",
    ])
    def test_flat_keyword_not_detected_for_non_flat(self, extractor, address):
        feats = extractor.transform([address])
        idx = _feat_idx("flat_keyword")
        assert feats[0, idx] == 0.0, (
            f"Expected 'flat_keyword'=0 for: '{address}'"
        )

    def test_floor_number_detected(self, extractor):
        feats = extractor.transform(["third floor wing b block 2"])
        idx = _feat_idx("floor_number")
        assert feats[0, idx] == 1.0

    def test_wing_block_detected(self, extractor):
        feats = extractor.transform(["wing a block 5 sector 3"])
        idx = _feat_idx("wing_block")
        assert feats[0, idx] == 1.0

    def test_housing_society_detected(self, extractor):
        feats = extractor.transform(["shivaji cooperative housing society pune"])
        idx = _feat_idx("housing_society")
        assert feats[0, idx] == 1.0


# ===========================================================================
# 3. Land / Plot keyword detection
# ===========================================================================


class TestLandKeywords:
    """Validate that land parcel and plot indicators are correctly detected."""

    @pytest.mark.parametrize("address", [
        "plot no 45 survey 12 andheri",
        "land parcel 34 district thane",
        "khasra number 89 village pune",
        "gata no 23 mouza nagpur",
        "plt 56 rs no 12",
    ])
    def test_plot_keyword_detected(self, extractor, address):
        feats = extractor.transform([address])
        idx = _feat_idx("plot_keyword")
        assert feats[0, idx] == 1.0, (
            f"Expected 'plot_keyword'=1 for: '{address}'"
        )

    @pytest.mark.parametrize("address", [
        "survey number 45 village thane",
        "svy 12 kokan",
    ])
    def test_survey_number_detected(self, extractor, address):
        feats = extractor.transform([address])
        idx = _feat_idx("survey_number")
        assert feats[0, idx] == 1.0

    @pytest.mark.parametrize("address", [
        "agricultural land plot 12 solapur",
        "agri land khasra 45",
        "farm land survey 23 village",
    ])
    def test_agricultural_detected(self, extractor, address):
        feats = extractor.transform([address])
        idx = _feat_idx("agricultural")
        assert feats[0, idx] == 1.0

    def test_village_gram_detected(self, extractor):
        feats = extractor.transform(["gram panchayat thane village"])
        idx = _feat_idx("village_gram")
        assert feats[0, idx] == 1.0

    def test_land_area_unit_detected(self, extractor):
        feats = extractor.transform(["2 acre land plot survey 45"])
        idx = _feat_idx("land_area_unit")
        assert feats[0, idx] == 1.0

    @pytest.mark.parametrize("address", [
        "flat 101 wing a",
        "apartment 5b tower c",
    ])
    def test_plot_keyword_not_for_flat(self, extractor, address):
        feats = extractor.transform([address])
        idx = _feat_idx("plot_keyword")
        assert feats[0, idx] == 0.0, (
            f"Expected 'plot_keyword'=0 for: '{address}'"
        )


# ===========================================================================
# 4. Commercial keyword detection
# ===========================================================================


class TestCommercialKeywords:
    """Validate that commercial property indicators are detected."""

    @pytest.mark.parametrize("address", [
        "shop number 5 commercial complex",
        "showroom 12 main road",
        "office building sector 2",
        "business park floor 3",
        "plaza mall unit 45",
    ])
    def test_commercial_keyword_detected(self, extractor, address):
        feats = extractor.transform([address])
        idx = _feat_idx("commercial_kw")
        assert feats[0, idx] == 1.0, (
            f"Expected 'commercial_kw'=1 for: '{address}'"
        )

    @pytest.mark.parametrize("address", [
        "factory number 12 industrial estate",
        "warehouse sector 5 godown area",
    ])
    def test_industrial_keyword_detected(self, extractor, address):
        feats = extractor.transform([address])
        idx = _feat_idx("industrial_kw")
        assert feats[0, idx] == 1.0

    def test_basement_detected(self, extractor):
        feats = extractor.transform(["basement parking unit 3"])
        idx = _feat_idx("basement_kw")
        assert feats[0, idx] == 1.0

    @pytest.mark.parametrize("address", [
        "flat 101 residential",
        "plot no 12 village",
    ])
    def test_commercial_not_for_residential(self, extractor, address):
        feats = extractor.transform([address])
        idx = _feat_idx("commercial_kw")
        assert feats[0, idx] == 0.0


# ===========================================================================
# 5. Statistical features
# ===========================================================================


class TestStatisticalFeatures:
    """Validate stat features are bounded and sensible."""

    def test_has_digit_for_numeric_address(self, extractor):
        feats = extractor.transform(["flat 101 wing a"])
        idx = _feat_idx("stat_has_digit")
        assert feats[0, idx] == 1.0

    def test_no_digit_for_no_number_text(self, extractor):
        feats = extractor.transform(["ground floor wing a residential block"])
        idx = _feat_idx("stat_has_digit")
        assert feats[0, idx] == 0.0

    def test_digit_ratio_bounded(self, extractor):
        feats = extractor.transform(["flat 101 sector 5 building 2"])
        idx = _feat_idx("stat_digit_ratio")
        assert 0.0 <= feats[0, idx] <= 1.0

    def test_normalized_length_bounded(self, extractor):
        feats = extractor.transform(["flat 101 wing a sector 5"])
        idx = _feat_idx("stat_norm_length")
        assert 0.0 <= feats[0, idx] <= 1.0

    def test_unique_ratio_bounded(self, extractor):
        feats = extractor.transform(["flat flat flat flat flat flat"])
        idx = _feat_idx("stat_unique_ratio")
        # very low unique ratio for repeated tokens
        assert feats[0, idx] < 0.5

    def test_all_features_non_negative(self, extractor):
        texts = [
            "flat 101 wing a",
            "plot no 45 survey 12",
            "shop commercial complex",
        ]
        feats = extractor.transform(texts)
        assert (feats >= 0).all()


# ===========================================================================
# 6. Edge cases
# ===========================================================================


class TestEdgeCases:
    def test_empty_string(self, extractor):
        feats = extractor.transform([""])
        assert feats.shape == (1, 20)
        # Binary indicators should all be 0
        assert feats[0, :15].sum() == 0.0

    def test_empty_list(self, extractor):
        feats = extractor.transform([])
        assert feats.shape == (0, 20)

    def test_none_like_empty_string(self, extractor):
        # Extractor receives pre-cleaned strings; simulate None→""
        feats = extractor.transform([""])
        assert feats.shape == (1, 20)

    def test_very_long_address(self, extractor):
        long_addr = "flat " * 50 + "number 101 wing a"
        feats = extractor.transform([long_addr])
        assert feats.shape == (1, 20)
        # Normalized length should be capped at 1.0
        idx = _feat_idx("stat_norm_length")
        assert feats[0, idx] == 1.0

    def test_mixed_case_detection(self, extractor):
        # Patterns are case-insensitive
        feats_lower = extractor.transform(["flat 101 wing a"])
        feats_upper = extractor.transform(["FLAT 101 WING A"])
        np.testing.assert_array_equal(
            feats_lower[0, :15], feats_upper[0, :15]
        )


# ===========================================================================
# 7. TextCleaner tests
# ===========================================================================


class TestTextCleaner:
    def test_abbreviation_expansion_fl(self, cleaner):
        result = cleaner.clean_address("fl 5 building")
        assert "flat" in result

    def test_abbreviation_expansion_apt(self, cleaner):
        result = cleaner.clean_address("apt 101 sector 5")
        assert "apartment" in result

    def test_ordinal_normalization(self, cleaner):
        result = cleaner.clean_address("3rd floor building")
        assert "third" in result

    def test_ordinal_1st(self, cleaner):
        result = cleaner.clean_address("1st floor wing a")
        assert "first" in result

    def test_lowercase(self, cleaner):
        result = cleaner.clean_address("FLAT 101 WING A")
        assert result == result.lower()

    def test_punctuation_removed(self, cleaner):
        result = cleaner.clean_address("flat, 101. wing-a!")
        assert "," not in result
        assert "." not in result
        assert "!" not in result

    def test_extra_whitespace_collapsed(self, cleaner):
        result = cleaner.clean_address("flat   101   wing    a")
        assert "  " not in result

    def test_none_returns_empty_string(self, cleaner):
        assert cleaner.clean_address(None) == ""

    def test_empty_string_returns_empty(self, cleaner):
        assert cleaner.clean_address("") == ""

    def test_clean_series(self, cleaner):
        inputs = ["fl 1", "APT 2", "3rd floor"]
        results = cleaner.clean_series(inputs)
        assert len(results) == 3
        assert all(isinstance(r, str) for r in results)
