"""Default paths and constants for the lungseg pipeline."""

from pathlib import Path

DEFAULT_DATASET_DIR = Path(r"C:\Users\Admin\MontgomerySet")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs"

EXPECTED_IMAGE_COUNT = 138
NUM_FOLDS = 5
VAL_FRACTION = 0.15
RANDOM_SEED = 42
CACHE_SIZE = (256, 256)
