from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
RUNTIME_DIR = PROJECT_ROOT / "runtime"

for directory in (DATA_DIR, REPORTS_DIR, RUNTIME_DIR):
    directory.mkdir(exist_ok=True)
