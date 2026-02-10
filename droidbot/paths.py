from pathlib import Path

# Repo root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Repo-level data
EXPERIENCE_DB_PATH = PROJECT_ROOT / "res/experience_db_path_empty.json"

# Output directories (recommended)
DEBUG_OUTPUT_DIR = PROJECT_ROOT / "debug-output"

OFFLINE_RESULTS_DIR = PROJECT_ROOT / "res/offline_results"

STAGE1_SUMMARY_DIR = OFFLINE_RESULTS_DIR / "stage1_summaries"
UTG_DIR = OFFLINE_RESULTS_DIR / "utg_results"

# Logging path
LOG_FILE_PATH = PROJECT_ROOT / "res/logfile"

# YOLO model path
YOLO_MODEL_PATH = PROJECT_ROOT / "res/best.pt"