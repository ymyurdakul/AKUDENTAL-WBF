"""Folders used by the scripts. All of them are inside the repository."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"  # data, trained detectors and their evaluation output
AKUDENTAL = TRAINING / "repo" / "AKUDENTAL"  # clone of https://github.com/melihoz/AKUDENTAL
PREDICTIONS = ROOT / "predictions"
RESULTS = ROOT / "results"
WORK = ROOT / "work"  # additional runs and external test (not tracked by git)
