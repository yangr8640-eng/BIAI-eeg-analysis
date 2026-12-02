"""Temporary-firmware serial EEG tools: offline logs and a live window."""

from .parser import analyze_log, analyze_text
from .plot import save_plot
from .summary import format_summary

__all__ = [
    "analyze_log",
    "analyze_text",
    "format_summary",
    "save_plot",
]
