"""Centralized, portable path definitions for the repository."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
FIGURES_DIR = ROOT_DIR / "figures"
LUMERICAL_DIR = ROOT_DIR / "lumerical"
MNIST_DIR = DATA_DIR / "mnist_data"

DATA_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
LUMERICAL_DIR.mkdir(parents=True, exist_ok=True)
