import json
from datetime import date

import httpx2
import pytest
from ccflow_etl import DatasetDefinition, LocalFileOutput

from ccflow_http import HTTPAuth, HTTPConfig, HTTPDatasetExtractModel, HTTPModel

DAY = date(2026, 11, 2)


def _extract(tmp_path, handler, request=None, dataset=None, **kwargs):
    request = request or {}
    store = LocalFileOutput(path=tmp_path / "store")
    return HTTPDatasetExtractModel(
        request=HTTPModel(
            config=HTTPConfig(base_url="https://api.example.test", transport=httpx2.MockTransport(handler)),
            **{"path": "/v1/events", "query": {"as_of": "{{ date }}"}, **request},
        ),
        dataset=DatasetDefinition(
            **{"name": "events", "key_template": "events/{year}/{date}.json", "store": store, "format": "json", **(dataset or {})}
        ),
        **kwargs,
    ), store


def test_extract_writes_paginated_response_for_the_date(tmp_path):
    def handler(request):
        if request.url.params.get("cursor") == "2":
            return httpx2.Response(200, json={"results": [{"id": 2}]})
        assert request.url.params["as_of"] == "2026-11-02"
        return httpx2.Response(200, json={"results": [{"id": 1}], "next_url": "https://api.example.test/v1/events?cursor=2"})

    model, store = _extract(tmp_path, handler, request={"paginate": True}, metadata={"source": "events-api"})

    result = model(DAY).value

    assert json.loads(store.file_path("events/2026/2026-11-02.json").read_bytes()) == {"results": [{"id": 1}, {"id": 2}]}
    assert (result["status"], result["pages"], result["source"]) == ("written", 2, "events-api")
    assert result["output_writes"][0]["metadata"] == {"date": "2026-11-02", "source": "events-api"}


def test_extract_skips_existing_partition_unless_overwriting(tmp_path):
    calls = []
    model, _ = _extract(tmp_path, lambda request: calls.append(request) or httpx2.Response(200, json={"results": []}))
    model(DAY)

    assert model(DAY).value["status"] == "exists"
    assert len(calls) == 1
    assert model.model_copy(update={"overwrite_output": True})(DAY).value["status"] == "written"
    assert len(calls) == 2


def test_extract_explain_does_no_network_or_storage_io(tmp_path):
    def handler(request):
        raise AssertionError("explain made a request")

    model, _ = _extract(tmp_path, handler, request={"auth": HTTPAuth(strategy="api_key_query", name="apiKey", value="secret")}, explain=True)

    result = model(DAY).value

    assert result["status"] == "planned"
    assert result["key"] == "events/2026/2026-11-02.json"
    assert result["request"]["params"] == {"as_of": "2026-11-02", "apiKey": "***"}
    assert not (tmp_path / "store").exists()


def test_extract_skips_dates_before_first_date(tmp_path):
    def handler(request):
        raise AssertionError("made a request before the first date")

    model, _ = _extract(tmp_path, handler, dataset={"first_date": date(2026, 12, 1)})

    assert model(DAY).value["status"] == "before_first_date"


def test_extract_writes_text_response_as_bytes_partition(tmp_path):
    model, store = _extract(
        tmp_path,
        lambda request: httpx2.Response(200, text="id\n1\n"),
        request={"path": "/v1/events/{{ date }}.csv", "query": {}, "response_format": "text"},
        dataset={"format": "bytes", "key_template": "events/{date}.csv"},
    )

    model(DAY)

    assert store.file_path("events/2026-11-02.csv").read_bytes() == b"id\n1\n"


def test_extract_rejects_formats_it_cannot_encode(tmp_path):
    model, _ = _extract(tmp_path, lambda request: httpx2.Response(200, json=[]), dataset={"format": "jsonl"})

    with pytest.raises(ValueError, match="cannot be written as jsonl"):
        model(DAY)
