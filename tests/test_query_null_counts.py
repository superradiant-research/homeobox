"""Metadata completeness checks on a pinned observation table."""

import obstore
import pyarrow as pa
import pytest

from homeobox.atlas import RaggedAtlas
from homeobox.pointer_types import SparseZarrPointer
from homeobox.schema import DatasetSchema, FeatureBaseSchema, HoxBaseSchema, PointerField


class CellSchema(HoxBaseSchema):
    counts: SparseZarrPointer | None = PointerField.declare(feature_space="gene_expression")
    label: str | None = None
    score: float | None = None
    tags: list[str | None] | None = None


@pytest.fixture(scope="module")
def atlas(tmp_path_factory):
    root = tmp_path_factory.mktemp("atlas")
    (root / "zarr_store").mkdir()
    store = obstore.store.LocalStore(prefix=str(root / "zarr_store"))
    schemas = {"cells": CellSchema}
    writer = RaggedAtlas.create(
        db_uri=str(root),
        obs_schemas=schemas,
        store=store,
        registry_schemas={"gene_expression": FeatureBaseSchema},
        dataset_table_name="datasets",
        dataset_schema=DatasetSchema,
    )
    table = writer.obs_table
    rows = [
        {"uid": "1", "dataset_uid": "a", "label": "", "score": float("nan"), "tags": [None]},
        {"uid": "2", "dataset_uid": "a", "label": None, "score": None, "tags": []},
        {"uid": "3", "dataset_uid": "b", "label": None, "score": 1.0, "tags": None},
    ]
    table.add(pa.Table.from_pylist(rows, schema=table.schema))
    writer.snapshot()
    table.add(pa.Table.from_pylist([{"uid": "4", "dataset_uid": "a"}], schema=table.schema))
    return RaggedAtlas.checkout_latest(str(root), obs_schemas=schemas, store=store)


def test_null_counts(atlas):
    assert atlas.query().null_counts("label") == {"label": 2}
    query = atlas.query().where("dataset_uid = 'a'").select(["uid"])
    assert query.null_counts(["label", "score", "tags"]) == {"label": 1, "score": 1, "tags": 0}
    assert query.to_polars().columns == ["uid"]
    assert atlas.query().where("uid = 'absent'").null_counts("score") == {"score": 0}
    limited = atlas.query().where("label IS NULL").offset(1).limit(1)
    assert limited.null_counts("label") == {"label": 1}


@pytest.mark.parametrize("columns", [[], ["label", "label"], ["missing"], [None]])
def test_null_counts_invalid_columns(atlas, columns):
    with pytest.raises(ValueError):
        atlas.query().null_counts(columns)


def test_null_counts_rejects_balanced_limit(atlas):
    with pytest.raises(ValueError, match="balanced_limit"):
        atlas.query().balanced_limit(2, "dataset_uid").null_counts("label")


def test_null_counts_projects_and_accumulates_batches(atlas, monkeypatch):
    class Scanner:
        def select(self, columns):
            assert columns == ["score", "label"]
            return self

        def to_batches(self):
            yield pa.record_batch({"label": [None, "a"], "score": [None, 1.0]})
            yield pa.record_batch({"label": ["b", None], "score": [None, None]})

    query = atlas.query()
    monkeypatch.setattr(query, "_build_base_query", Scanner)
    assert query.null_counts(["score", "label"]) == {"score": 3, "label": 2}
