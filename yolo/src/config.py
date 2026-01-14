from pathlib import Path

# `BASE_DIR = Path(__file__).resolve().parent.parent` is setting the `BASE_DIR` variable to the parent
# directory of the parent directory of the current Python script file.
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
DATA_YAML = DATA_DIR / "data.yaml"

MODEL_NAME = "yolov8n.pt"

IMG_SIZE = 640
BATCH_SIZE = 16
EPOCHS = 10
CONF_THRESHOLD = 0.4

DEVICE = "cpu"  # or "cpu"

RESULTS_DIR = BASE_DIR / "results"
