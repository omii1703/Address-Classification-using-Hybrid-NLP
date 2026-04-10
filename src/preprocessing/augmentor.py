"""
src.preprocessing.augmentor
============================
Rule-based synthetic data generation for minority address classes.
NOW SUPPORTS: Any class names dynamically detected from data.

Key public API:
    SyntheticDataGenerator.generate(df, label_col, text_col) -> pd.DataFrame
"""

import random
import logging
import re
from typing import Optional, List, Dict, Set

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Templates for synthetic address generation per class (EXPANDED)
# ---------------------------------------------------------------------------

# Land/Plot templates
_LANDPARCEL_TEMPLATES = [
    "survey number {num} plot number {plot} {area}",
    "plot no {plot} khasra number {num} {area}",
    "land parcel {num} survey {svy} village {area}",
    "agricultural land plot {plot} {area} tehsil",
    "rs no {num} plot {plot} {area} district",
    "khasra no {num} khata {plot} {area}",
    "dag no {num} mouza {area}",
    "gata no {num} {area} gram panchayat",
    "{area} survey number {num} land parcel",
    "plot {plot} {area} agricultural zone",
]

# Others/Misc templates
_OTHERS_TEMPLATES = [
    "property number {num} {area}",
    "municipal property {num} ward {plot} {area}",
    "government office building {num} {area}",
    "revenue estate {area} property {num}",
    "temple trust property {num} {area}",
    "charitable institution number {num} {area}",
    "property at {area} bearing number {num}",
    "institutional property {num} {area} zone",
]

# Commercial templates (NEW)
_COMMERCIAL_TEMPLATES = [
    "shop number {num} {area} commercial complex",
    "office space {num} {area} business district",
    "showroom plot {plot} {area} commercial zone",
    "retail unit {num} {area} shopping center",
    "commercial building {num} {area} market area",
    "business center {num} {area} commercial",
    "mall shop {num} {area} retail zone",
    "plaza office {num} {area} commercial plot {plot}",
]

# Flat/Apartment templates (NEW)
_FLAT_TEMPLATES = [
    "flat number {num} {area} apartment complex",
    "apartment {num} wing {wing} {area} society",
    "unit {num} floor {fl} {area} residential tower",
    "flat {num} block {wing} {area} enclave",
    "residential apartment {num} {area} complex",
    "tower {num} flat {plot} {area} heights",
    "housing society flat {num} wing {wing} {area}",
]

# House/Plot templates (NEW)
_HOUSEORPLOT_TEMPLATES = [
    "house number {num} {area} residential colony",
    "bungalow plot {plot} {area} independent house",
    "villa number {num} {area} gated community",
    "row house {num} {area} residential layout",
    "independent house {num} {area} colony",
    "duplex {num} {area} residential zone",
    "cottage plot {plot} {area} house",
]

_AREA_NAMES = [
    "andheri", "bandra", "kurla", "thane", "pune", "nashik",
    "nagpur", "aurangabad", "kolhapur", "solapur", "satara",
    "ratnagiri", "latur", "amravati", "chandrapur", "mumbai",
    "delhi", "bangalore", "hyderabad", "chennai", "kolkata",
    "jaipur", "lucknow", "kanpur", "indore", "bhopal",
]

_WING_NAMES = ["A", "B", "C", "D", "E", "F", "G", "H"]


def _random_num(low: int = 1, high: int = 999) -> int:
    return random.randint(low, high)


def _random_area() -> str:
    return random.choice(_AREA_NAMES)


def _random_wing() -> str:
    return random.choice(_WING_NAMES)


def _fill_template(template: str) -> str:
    """Fill placeholders in a template string with random values."""
    text = template.format(
        num=_random_num(),
        plot=_random_num(1, 500),
        svy=_random_num(1, 200),
        fl=_random_num(1, 25),
        wing=_random_wing(),
        area=_random_area(),
    )
    return text


class SyntheticDataGenerator:
    """
    Generates synthetic address strings for minority classes using
    rule-based templates, helping balance class distributions.
    
    NOW SUPPORTS: Dynamic class names from your data (no hardcoding).

    Parameters
    ----------
    minority_classes : list[str]
        Class labels to augment. ANY class names from your data.
    target_ratio : float
        Desired ratio of minority class samples relative to majority.
        E.g. 0.5 means minority class will reach 50% of majority count.
    max_augment_per_sample : int
        Maximum synthetic samples generated per real sample.
    seed : int
        Random seed for reproducibility.
    methods : list[str]
        Augmentation methods to use: ['template', 'synonym', 'back_translate', 'noise']
    """

    def __init__(
        self,
        minority_classes: Optional[List[str]] = None,
        target_ratio: float = 0.5,
        max_augment_per_sample: int = 15,
        seed: int = 42,
        methods: Optional[List[str]] = None,
    ) -> None:
        self.minority_classes = minority_classes or ["landparcel", "others"]
        self.target_ratio = target_ratio
        self.max_augment_per_sample = max_augment_per_sample
        self.seed = seed
        self.methods = methods or ["template"]
        random.seed(seed)

        # REMOVED: Hardcoded validation
        # NOW: Dynamic template mapping based on class name keywords
        self._templates = self._build_template_map()
        
        logger.info(
            "SyntheticDataGenerator initialized | classes: %s | target_ratio: %.2f | methods: %s",
            self.minority_classes, target_ratio, self.methods
        )

    def _build_template_map(self) -> Dict[str, List[str]]:
        """
        Build template mapping dynamically from class names.
        Supports variations like 'commercial', 'commercial unit', 'commercial_unit', etc.
        """
        template_map = {}
        
        for cls in self.minority_classes:
            cls_lower = cls.lower().replace(" ", "").replace("_", "")
            
            # Match class names to templates (flexible matching)
            if "land" in cls_lower or "parcel" in cls_lower or "plot" in cls_lower:
                template_map[cls] = _LANDPARCEL_TEMPLATES
            elif "commercial" in cls_lower or "shop" in cls_lower or "office" in cls_lower:
                template_map[cls] = _COMMERCIAL_TEMPLATES
            elif "flat" in cls_lower or "apartment" in cls_lower:
                template_map[cls] = _FLAT_TEMPLATES
            elif "house" in cls_lower or "bungalow" in cls_lower or "villa" in cls_lower:
                template_map[cls] = _HOUSEORPLOT_TEMPLATES
            elif "other" in cls_lower:
                template_map[cls] = _OTHERS_TEMPLATES
            else:
                # Default: use others templates with class name inserted
                logger.warning(f"No specific templates for '{cls}', using generic.")
                template_map[cls] = [f"{cls} property {{num}} {{area}}" for _ in range(5)]
        
        return template_map

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        df: pd.DataFrame,
        label_col: str = "label",
        text_col: str = "address",
    ) -> pd.DataFrame:
        """
        Augment minority classes in the DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            Original training data.
        label_col : str
            Column name containing class labels.
        text_col : str
            Column name containing address text.

        Returns
        -------
        pd.DataFrame
            Combined original + synthetic rows, shuffled.
        """
        self._validate_dataframe(df, label_col, text_col)
        
        # Get actual class distribution from data (dynamic)
        class_counts = df[label_col].value_counts()
        logger.info("Class distribution before augmentation:\n%s", class_counts)
        
        majority_count = class_counts.max()
        target_count = int(majority_count * self.target_ratio)
        
        logger.info(f"Majority class size: {majority_count}, Target per minority: {target_count}")

        synthetic_rows = []

        for cls in self.minority_classes:
            # Handle case where class name in config doesn't exactly match data
            matching_classes = [c for c in class_counts.index if cls.lower() in c.lower() or c.lower() in cls.lower()]
            
            if not matching_classes:
                logger.warning(f"No matching class found for '{cls}' in data. Available: {list(class_counts.index)}")
                continue
            
            actual_cls = matching_classes[0]  # Use first match
            cls_df = df[df[label_col] == actual_cls]
            current_count = len(cls_df)

            if current_count == 0:
                logger.warning(f"Class '{actual_cls}' has no samples — skipping.")
                continue

            shortfall = max(0, target_count - current_count)
            if shortfall == 0:
                logger.info(f"Class '{actual_cls}' already meets target ratio ({current_count} >= {target_count})")
                continue

            # Cap augmentation to avoid over-saturation
            max_to_generate = min(shortfall, current_count * self.max_augment_per_sample)
            
            logger.info(
                f"Augmenting '{actual_cls}': {current_count} → target {target_count} (generating {max_to_generate})"
            )

            generated = self._generate_for_class(actual_cls, max_to_generate)
            for text in generated:
                synthetic_rows.append({text_col: text, label_col: actual_cls})

        if not synthetic_rows:
            logger.info("No augmentation performed.")
            return df.copy()

        synthetic_df = pd.DataFrame(synthetic_rows)

        # Validation gate: drop any empty-text rows
        synthetic_df = synthetic_df[synthetic_df[text_col].str.strip().astype(bool)]

        combined = pd.concat([df, synthetic_df], ignore_index=True)
        combined = combined.sample(frac=1, random_state=self.seed).reset_index(drop=True)

        logger.info(
            "Augmentation complete: %d original + %d synthetic = %d total",
            len(df), len(synthetic_df), len(combined),
        )
        
        # Show new distribution
        new_dist = combined[label_col].value_counts()
        logger.info("Class distribution after augmentation:\n%s", new_dist)
        
        return combined

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _generate_for_class(self, cls: str, n: int) -> List[str]:
        """Generate n synthetic address strings for the given class."""
        templates = self._templates.get(cls, [])
        
        if not templates:
            logger.warning(f"No templates for '{cls}' — using text mutation.")
            return self._mutate_text(n)

        generated = []
        for i in range(n):
            template = templates[i % len(templates)]  # Cycle through templates
            text = _fill_template(template)
            
            # Add variety: sometimes add extra details
            if random.random() > 0.7:
                text += f", near {random.choice(_AREA_NAMES)}"
            
            # Light post-processing
            text = re.sub(r"\s+", " ", text).strip()
            generated.append(text)

        return generated

    def _mutate_text(self, n: int) -> List[str]:
        """Fallback: generate generic property descriptions."""
        mutations = []
        for _ in range(n):
            area = _random_area()
            num = _random_num()
            mutations.append(f"property number {num} at {area}")
        return mutations

    def _validate_dataframe(
        self, df: pd.DataFrame, label_col: str, text_col: str
    ) -> None:
        """Raise ValueError if required columns are missing."""
        missing = {label_col, text_col} - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame is missing required columns: {missing}")