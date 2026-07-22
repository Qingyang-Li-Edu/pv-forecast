import pytest

from tests.pipeline.pipeline_helpers import run_pipeline_case

CASES = [
    ("hangyan", "single_point"),
    ("hangyan", "ultra_short"),
    ("hangyan", "day_ahead"),
    ("hangyan", "short_term"),
    ("hangyan", "medium_term"),
    ("stanford", "single_point"),
    ("stanford", "ultra_short"),
    ("stanford", "day_ahead"),
    ("stanford", "short_term"),
    ("stanford", "medium_term"),
]


@pytest.mark.parametrize(
    "site,scale",
    CASES,
    ids=[f"{site}_{scale}" for site, scale in CASES],
)
def test_lightgbm_pipeline_e2e(site, scale):
    run_pipeline_case(site, scale)
