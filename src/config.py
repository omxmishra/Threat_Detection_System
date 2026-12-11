from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "TrafficLabelling"
RESULTS_DIR = ROOT / "results"
PROCESSED_PATH = RESULTS_DIR / "processed.joblib"
SCALER_PATH = RESULTS_DIR / "scaler.joblib"
SUMMARY_PATH = RESULTS_DIR / "data_summary.json"

SEED = 42
SEQ_LEN = 10
MIN_WINDOWS_PER_CLASS = 10
VAL_SIZE = 0.15
TEST_SIZE = 0.15
CLIP_VALUE = 10.0
SCALER_CHUNK = 20000

BENIGN_LABEL = "BENIGN"
LABEL_COLUMN = "Label"
TIME_COLUMN = "Timestamp"
ID_COLUMNS = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Timestamp", "Fwd Header Length.1"]