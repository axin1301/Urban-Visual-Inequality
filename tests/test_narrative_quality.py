"""CPU-only tests for narrative quality gating."""
import importlib.util
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("pilot_sqlite",ROOT/"scripts/pilot_sqlite.py")
pilot=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)

def test_standardized_complete():
    t="""1. Vegetation: Trees are visible.
2. Built form: Low buildings are visible.
3. Building condition: Not assessable.
4. Outdoor amenities: A sports field is visible.
5. Visible deterioration: Not assessable.
6. Variation across images: Only one image provided; between-image variation is not assessable."""
    result=pilot.standardized_quality(t)
    assert result["complete"]
    assert result["dimensions_found"]==6

def test_missing_sixth_not_complete():
    t="""1. Vegetation: Trees.
2. Built form: Buildings.
3. Building condition: Intact.
4. Outdoor amenities: Field.
5. Visible deterioration: Not assessable."""
    result=pilot.standardized_quality(t)
    assert not result["complete"]
    assert result["dimensions_found"]==5

def test_wrong_heading_not_complete():
    t="""1. Vegetation: Trees.
2. Built form: Buildings.
3. Building condition: Not assessable.
4. Outdoor amenities: Field.
5. Visible deterioration: Not assessable.
6. Other thoughts: An invented label."""
    assert not pilot.standardized_quality(t)["complete"]

def test_empty_item_not_complete():
    t="""1. Vegetation: Trees.
2. Built form: Buildings.
3. Building condition:
4. Outdoor amenities: Field.
5. Visible deterioration: Not assessable.
6. Variation across images: Different views."""
    assert not pilot.standardized_quality(t)["complete"]
