from typing import Any

from ccflow import CallableModel, DateContext, Flow, GenericResult
from ccflow_etl import DatasetDefinition, PayloadCodec
from pydantic import Field

from .base import HTTPModel, safe_request_dump

__all__ = ("HTTPDatasetExtractModel",)

# Payload codec formats for the dataset formats an HTTP response can be written as.
_CODEC_FORMATS: dict[str, Any] = {"json": "json", "csv": "csv", "csv.gz": ["csv", "gzip"], "parquet": "parquet", "bytes": "binary"}


class HTTPDatasetExtractModel(CallableModel):
    """Fetch one HTTP response per date and write it as that date's partition of ``dataset``.

    The date reaches the request as the template value ``date`` (ISO format), so ``request.path``, ``request.query``,
    and ``request.headers`` can place it, for example ``query: {as_of: "{{ date }}"}``. A request that does not use it
    captures the endpoint's current state under the run date. ``request`` can be any ``HTTPModel``, so auth,
    pagination, retries, and accepted statuses are configured there.

    The response value is encoded for the dataset's format: JSON values for ``json``, rows for ``csv`` and ``parquet``,
    and bytes or text for ``bytes``. An existing partition is skipped before the request unless ``overwrite_output``
    is set, and ``explain`` returns the plan without network or storage I/O.
    """

    request: HTTPModel
    dataset: DatasetDefinition
    metadata: dict[str, Any] = Field(default_factory=dict, description="Fields recorded in the plan and in each written artifact's metadata.")
    explain: bool = False
    overwrite_output: bool = False

    @property
    def context_type(self) -> type[DateContext]:
        return DateContext

    @property
    def result_type(self) -> type[GenericResult]:
        return GenericResult

    @Flow.call
    def __call__(self, context: DateContext) -> GenericResult:
        if self.dataset.format not in _CODEC_FORMATS:
            raise ValueError(f"HTTP responses cannot be written as {self.dataset.format} partitions")
        value = context.date
        request_context = self.request.context_type(template_values={"date": value.isoformat()})
        plan = {
            **self.dataset.plan(value),
            **self.metadata,
            "request": safe_request_dump(self.request.build_request(request_context)),
            "will_call_network": False,
            "will_publish_output": False,
        }
        if self.dataset.first_date is not None and value < self.dataset.first_date:
            return GenericResult(value={**plan, "status": "before_first_date"})
        if self.explain:
            return GenericResult(value={**plan, "status": "planned"})
        if not self.overwrite_output and self.dataset.exists(value):
            return GenericResult(value={**plan, "status": "exists"})

        result = self.request(request_context)
        payload = PayloadCodec(format=_CODEC_FORMATS[self.dataset.format]).encode(result.value)
        writes = self.dataset.write_bytes(value, payload, metadata=self.metadata, overwrite=self.overwrite_output)
        return GenericResult(
            value={
                **plan,
                "status": writes[-1]["status"],
                "will_call_network": True,
                "will_publish_output": True,
                "status_code": result.status_code,
                "attempts": result.attempts,
                "pages": result.pages,
                "rate_limit": result.rate_limit,
                "retry_events": result.retry_events,
                "retry_summary": result.retry_summary,
                "output_writes": writes,
            }
        )
