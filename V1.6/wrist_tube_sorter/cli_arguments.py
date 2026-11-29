"""Shared command-line value parsers."""

from __future__ import annotations

import argparse


def slot_name(value: str) -> str:
    """Parse one A1..K10 slot name while excluding row I."""
    name = value.strip().upper()
    rows = "ABCDEFGHJK"
    if len(name) < 2 or name[0] not in rows:
        raise argparse.ArgumentTypeError("slot must be A1..K10 without row I")
    try:
        column = int(name[1:])
    except ValueError as error:
        raise argparse.ArgumentTypeError("slot column must be 1..10") from error
    if not 1 <= column <= 10:
        raise argparse.ArgumentTypeError("slot column must be 1..10")
    return f"{name[0]}{column}"
