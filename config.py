"""Study settings."""
from pathlib import Path

# Western US: south, north, west, east (degrees)
AREA = (31, 49, -125, -102)

DEV_YEARS = (2022, 2023)  # used to build and choose models
TEST_YEAR = 2021          # looked at once, at the end
YEARS = (TEST_YEAR, *DEV_YEARS)

# Drop stations whose listed elevation is further than this from 30 m terrain (m).
MAX_ELEVATION_ERROR = 100

DATA = Path(__file__).parent / "data" / "west"
RESULTS = Path(__file__).parent / "results"

# Daily study
DAILY = DATA.parent / "daily"
DAILY_DEV = (2022, 2023)  # used to build and choose models
DAILY_TEST = 2020         # looked at once, at the end
DAILY_YEARS = (DAILY_TEST, *DAILY_DEV)

# Hourly study: the same day for every station
HOURLY = DATA.parent / "hourly"
HOURLY_TEST = 2019        # looked at once, at the end
HOURLY_YEARS = (HOURLY_TEST, *DAILY_DEV)

# Third study: corrected days for every network, model improved in versions
ROUNDS = DATA.parent / "rounds"
FINAL_TEST = 2025         # looked at once, at the end

# Basin round: cold air in closed basins
SECOND_TEST = 2026        # looked at once, at the end. January to November, as far as NOAA's grid goes
