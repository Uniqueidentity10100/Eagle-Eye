"""Shared helpers for training and evaluation.

Keep this package import light. Login-node preflights import
``utils.config``. Importing ``utils.seed`` here would load torch.
"""
