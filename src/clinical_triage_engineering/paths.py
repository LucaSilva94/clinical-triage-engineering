"""Caminhos do projeto, sem dependências de treino (usados também pela API)."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
