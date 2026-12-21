"""Copy the whole results/ folder to results_backups/results_<date-time>/ before a rerun.
The backup lives OUTSIDE results/, so no stage script can pick up the old CSVs by mistake.
Usage: python scripts/tools/backup_results.py"""
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    from src.utils import result_dir
    results = result_dir("D").parent
    dest = ROOT / "results_backups" / f"results_{datetime.now():%Y%m%d_%H%M%S}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(results, dest)
    n = sum(1 for _ in dest.rglob("*") if _.is_file())
    print(f"backed up {n} files: {results} -> {dest}")


if __name__ == "__main__":
    main()
