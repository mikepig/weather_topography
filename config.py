"""Study settings."""
from pathlib import Path

# Western US: south, north, west, east (degrees)
AREA = (31, 49, -125, -102)

DEV_YEARS = (2022, 2023)  # used to build and choose models
TEST_YEAR = 2021          # looked at once, at the end
YEARS = (TEST_YEAR, *DEV_YEARS)

# Drop stations whose listed elevation is further than this from USGS terrain (m).
MAX_ELEVATION_ERROR = 100

DATA = Path(__file__).parent / "data" / "west"
RESULTS = Path(__file__).parent / "results"
