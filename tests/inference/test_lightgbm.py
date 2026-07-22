import pytest

from tests.inference.inference_helpers import SCALES, SITES, run_request_json_inference_case


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("site", SITES)
def test_online_inference(site: str, scale: str):
    run_request_json_inference_case(site, scale)
