"""HTML reports: one page per call with a clip of every failure, and a summary page for a whole run."""

from .html import call_report, run_report

__all__ = ["call_report", "run_report"]
