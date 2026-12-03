from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, Form, Request, UploadFile

from decisense.api.deps import Context, DatasetLimit, Principal
from decisense.common.errors import InvalidRequestError, NotFoundError, UploadTooLargeError
from decisense.contracts.api import (
    DatasetListResponse,
    DatasetResponse,
    DatasetSummary,
    SampleDatasetRequest,
)
from decisense.contracts.dataset import DatasetMeta

router = APIRouter(prefix="/datasets", tags=["datasets"])

# Bundled synthetic datasets: key -> (file under SAMPLE_DATA_DIR, display name)
SAMPLE_DATASETS: dict[str, tuple[str, str]] = {
    "retail": ("retail_synthetic.csv", "Retail transactions (synthetic)"),
}
_CHUNK = 1024 * 1024


def _summary(meta: DatasetMeta) -> DatasetSummary:
    return DatasetSummary(
        id=meta.id,
        name=meta.name,
        filename=meta.filename,
        file_type=meta.file_type,
        size_bytes=meta.size_bytes,
        row_count=meta.profile.row_count,
        column_count=meta.profile.column_count,
        is_synthetic=meta.is_synthetic,
        created_at=meta.created_at,
    )


async def _read_limited(file: UploadFile, limit: int) -> bytes:
    """Read an upload without ever holding more than `limit` bytes plus one chunk."""
    chunks: list[bytes] = []
    total = 0
    while chunk := await file.read(_CHUNK):
        total += len(chunk)
        if total > limit:
            raise UploadTooLargeError(
                f"The file is larger than the {limit // (1024 * 1024)} MB limit.",
                details={"limit_bytes": limit},
            )
        chunks.append(chunk)
    return b"".join(chunks)


@router.post("", response_model=DatasetResponse, status_code=201, dependencies=[DatasetLimit])
async def upload_dataset(
    request: Request,
    ctx: Context,
    principal: Principal,
    file: Annotated[UploadFile, File(description="A .csv or .xlsx file")],
    name: Annotated[str | None, Form(max_length=200)] = None,
) -> DatasetResponse:
    limit = ctx.settings.max_upload_bytes
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit + _CHUNK:
        raise UploadTooLargeError(
            f"The file is larger than the {ctx.settings.max_upload_mb} MB limit.",
            details={"limit_bytes": limit},
        )
    data = await _read_limited(file, limit)
    meta = ctx.ingestion.ingest(
        filename=file.filename or "upload", data=data, owner=principal, name=name
    )
    return DatasetResponse(dataset=meta)


@router.post(
    "/sample", response_model=DatasetResponse, status_code=201, dependencies=[DatasetLimit]
)
def load_sample_dataset(
    body: SampleDatasetRequest, ctx: Context, principal: Principal
) -> DatasetResponse:
    entry = SAMPLE_DATASETS.get(body.name)
    if entry is None:
        raise InvalidRequestError(
            f"Unknown sample dataset '{body.name}'.", details={"available": sorted(SAMPLE_DATASETS)}
        )
    filename, display_name = entry
    path = ctx.settings.sample_data_dir / filename
    if not path.is_file():
        raise NotFoundError(
            "The sample dataset file is missing. Run: uv run python scripts/generate_sample_data.py"
        )
    meta = ctx.ingestion.ingest(
        filename=filename,
        data=path.read_bytes(),
        owner=principal,
        name=display_name,
        is_synthetic=True,
    )
    return DatasetResponse(dataset=meta)


@router.get("", response_model=DatasetListResponse)
def list_datasets(ctx: Context, principal: Principal) -> DatasetListResponse:
    return DatasetListResponse(datasets=[_summary(m) for m in ctx.datasets.list(principal)])


@router.get("/{dataset_id}", response_model=DatasetResponse)
def get_dataset(dataset_id: str, ctx: Context, principal: Principal) -> DatasetResponse:
    stored = ctx.datasets.get(dataset_id, principal)
    if stored is None:
        raise NotFoundError("Dataset not found.")
    return DatasetResponse(dataset=stored.meta)


@router.delete("/{dataset_id}", status_code=204)
def delete_dataset(dataset_id: str, ctx: Context, principal: Principal) -> None:
    if not ctx.ingestion.delete(dataset_id, principal):
        raise NotFoundError("Dataset not found.")
