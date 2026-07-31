"""Static reporting for published PV forecast candidates."""

from .html_report import generate_candidate_reports, generate_site_report

__all__ = ["generate_candidate_reports", "generate_site_report"]
