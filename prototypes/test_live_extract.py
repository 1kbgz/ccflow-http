"""Opt-in public HTTP check. The only writes are to pytest's temporary directory."""

import json
import os
from datetime import date
from pathlib import Path

import pytest
from hydra.utils import instantiate
from omegaconf import OmegaConf


@pytest.mark.live
@pytest.mark.skipif(os.environ.get("CCFLOW_RUN_LIVE") != "1", reason="requires public PyPI access")
def test_pypi_snapshot_and_skip(tmp_path):
    cfg = OmegaConf.load(Path(__file__).with_name("extract.yaml"))
    cfg.dataset.store.path = str(tmp_path)
    cfg.request.config.base_url = "https://pypi.org"
    cfg.request.path = "/pypi/ccflow/json"
    cfg.request.query = {}
    cfg.request.paginate = False
    model = instantiate(cfg, _convert_="all")
    day = date.today()
    result = model(day).value
    assert result["status"] == "written" and result["status_code"] == 200
    assert json.loads(model.dataset.read_bytes(day))["info"]["name"] == "ccflow"
    assert model(day).value["status"] == "exists"
