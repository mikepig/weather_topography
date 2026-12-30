"""Study settings."""
from pathlib import Path

YEAR = 2023

# south, north, west, east (degrees)
REGIONS = {
    "UT": (39, 42, -113, -109),  # Wasatch and Uinta mountains
    "AZ": (33, 36, -113, -109),  # Mogollon Rim
    "CA": (36, 39, -121, -117),  # Sierra Nevada
}

DATA = Path(__file__).parent / "data"
RESULTS = Path(__file__).parent / "results"
