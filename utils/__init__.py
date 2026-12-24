"""Shared helpers for training and evaluation.

Re-exports config loading and seeding so a caller can import the two
setup helpers from ``utils`` without naming each module. Other helpers
stay on their own modules because training and eval import them directly.
"""

from utils.config import load_config
from utils.seed import set_seed

__all__ = ["load_config", "set_seed"]
