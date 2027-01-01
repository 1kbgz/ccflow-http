"""Throwaway pacing experiment for sequential calls through one configured HTTP model."""

import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx2
from hydra.utils import instantiate
from omegaconf import OmegaConf
from pydantic import PrivateAttr

from ccflow_http import HTTPModel


class PacedHTTPModel(HTTPModel):
    """Keep the existing page/retry policy's clock across partition boundaries."""

    _last_start: float | None = PrivateAttr(default=None)

    def _throttle(self, previous_started_at):
        self._last_start = super()._throttle(self._last_start)
        return self._last_start


if __name__ == "__main__":
    starts = []
    clock = [0.0]

    def respond(request):
        assert request.url.params["as_of"] == current.isoformat()
        starts.append(clock[0])
        if request.url.params.get("cursor"):
            return httpx2.Response(200, json={"results": [2]})
        return httpx2.Response(200, json={"results": [1], "next_cursor": "next"})

    def wait(seconds):
        clock[0] += seconds

    with TemporaryDirectory() as directory, patch("ccflow_http.base.monotonic", lambda: clock[0]), patch("ccflow_http.base.sleep", wait):
        config = OmegaConf.load(Path(__file__).with_name("extract.yaml"))
        config.dataset.store.path = directory
        model = instantiate(config, _convert_="all")
        model.request.config.transport = httpx2.MockTransport(respond)
        day = date(2026, 1, 1)
        plan = model.model_copy(update={"explain": True})(day).value
        assert plan["status"] == "planned" and not starts and not list(Path(directory).iterdir())
        for current in (day, day.replace(day=2)):
            result = model(current).value
            assert result["pages"] == 2 and json.loads(model.dataset.read_bytes(current)) == {"results": [1, 2]}
        assert model(day).value["status"] == "exists"
        assert starts == [0, 0.5, 1, 1.5], starts
        print("Mock HTTP: YAML extract, explain, two pages per day, cross-day pacing and skip verified")
