#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import re
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, replace
from http.client import IncompleteRead
from pathlib import Path
from typing import Any, BinaryIO
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlparse
from urllib.request import Request, urlopen
from uuid import UUID

from PIL import Image

from collectorvision_catalog import (
    CatalogBuild,
    CatalogDescriptor,
    RecognitionRow,
    SourceRevision,
    ValidationError,
    build_catalog,
    catalog_row_key,
    load_catalog_build,
    manifest_filename_for_catalog,
    max_source_updated_at,
    normalize_rfc3339_utc,
    validate_artifacts,
    write_catalog_index,
)
from collectorvision_catalog.artifacts import Embedder, ImageLoader, default_image_loader
from collectorvision_catalog.quality import apply_quality_rules, load_quality_rules
from collectorvision_catalog.sources.scryfall import normalize_scryfall_card
from collectorvision_catalog.sources.snapshots import SourceSnapshot
from collectorvision_catalog.sources.tcgcsv import normalize_tcgcsv_product

USER_AGENT = "CollectorVisionCatalog/0.1 (+https://github.com/HanClinto/CollectorVisionCatalog)"
IMAGE_SUFFIXES = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".webp"}
_GZIP_MAGIC = b"\x1f\x8b"
_MAX_JSON_VALUE_CHARS = 16 * 1024 * 1024
# Keep the published catalog identity when only the runtime preprocessing changes.
MILO1_MODEL_ID = (
    "collectorvision@9d45a37ebfe40f22ece70507015645de134dc3ec:"
    "milo-1.0.0@sha256:bd13d8d60383c69da04dce261f32e93fdaeaa8fd618fbc991e7385f71b3d45df"
)
DEFAULT_CACHE_ROOT = Path(os.environ.get("COLLECTORVISION_CACHE_ROOT", "data-cache"))
MAX_SCRYFALL_IMAGE_REVISION_GAP_SECONDS = 3 * 24 * 60 * 60


class TCGplayerImageUnavailable(ValidationError):
    pass


@dataclass(frozen=True)
class CatalogConfig:
    key: str
    source: dict[str, Any]
    embedding_model: str
    max_changed_rows: int
    enabled: bool
    seed_required: bool
    descriptor: CatalogDescriptor


def load_config(path: Path) -> list[CatalogConfig]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 2:
        raise ValidationError("config schema_version must be 2")
    raw_catalogs = payload.get("catalogs")
    if not isinstance(raw_catalogs, list):
        raise ValidationError("config catalogs must be a list")
    catalogs: list[CatalogConfig] = []
    seen_keys: set[str] = set()
    recommended_profiles: set[tuple[str, str, str]] = set()
    for index, raw in enumerate(raw_catalogs):
        if not isinstance(raw, dict):
            raise ValidationError(f"config catalogs[{index}] must be an object")
        key = _required_text(raw.get("key"), f"catalogs[{index}].key")
        if key in seen_keys:
            raise ValidationError(f"duplicate catalog key {key!r}")
        seen_keys.add(key)
        source = raw.get("source")
        if not isinstance(source, dict):
            raise ValidationError(f"catalog {key!r} source must be an object")
        _required_text(source.get("type"), f"catalog {key!r} source.type")
        descriptor_payload = raw.get("descriptor")
        if not isinstance(descriptor_payload, dict):
            raise ValidationError(f"catalog {key!r} descriptor must be an object")
        descriptor = CatalogDescriptor.from_dict(descriptor_payload)
        recommendation_key = (
            descriptor.game,
            descriptor.source,
            _required_text(raw.get("embedding_model"), f"catalog {key!r} embedding_model"),
        )
        if descriptor.recommended and recommendation_key in recommended_profiles:
            raise ValidationError(
                "at most one profile may be recommended per game/source/embedding model"
            )
        if descriptor.recommended:
            recommended_profiles.add(recommendation_key)
        catalogs.append(
            CatalogConfig(
                key=key,
                source=source,
                embedding_model=_required_text(
                    raw.get("embedding_model"), f"catalog {key!r} embedding_model"
                ),
                max_changed_rows=_non_negative_int(
                    raw.get("max_changed_rows", 5000),
                    f"catalog {key!r} max_changed_rows",
                ),
                enabled=bool(raw.get("enabled", False)),
                seed_required=bool(raw.get("seed_required", True)),
                descriptor=descriptor,
            )
        )
    return catalogs


SCRYFALL_BULK_INDEX_URL = "https://api.scryfall.com/bulk-data"
TCGCSV_LAST_UPDATED_URL = "https://tcgcsv.com/last-updated.txt"


def scryfall_revision_from_entry(entry: Mapping[str, Any]) -> SourceRevision:
    bulk_type = _required_text(entry.get("type"), "Scryfall bulk type")
    download_url = _required_text(
        entry.get("jsonl_download_uri"), f"Scryfall {bulk_type} JSONL download"
    )
    bulk_id = str(entry.get("id") or bulk_type)
    return SourceRevision(
        source_type="scryfall",
        source_name=bulk_type,
        updated_at=normalize_rfc3339_utc(
            _required_text(entry.get("updated_at"), f"Scryfall {bulk_type} updated_at")
        ),
        uri=download_url,
        identity=bulk_id,
    )


def fetch_scryfall_revision(source: Mapping[str, Any]) -> SourceRevision:
    bulk_type = _required_text(source.get("bulk_type"), "scryfall bulk_type")
    if source.get("bulk_uri") is not None:
        uri = _normalize_bulk_uri(_required_text(source.get("bulk_uri"), "scryfall bulk_uri"))
        return SourceRevision(
            source_type="scryfall",
            source_name=bulk_type,
            updated_at=normalize_rfc3339_utc(
                _required_text(
                    source.get("bulk_updated_at"),
                    "scryfall bulk_updated_at",
                )
            ),
            uri=uri,
            identity=_required_text(
                source.get("bulk_identity", uri),
                "scryfall bulk_identity",
            ),
        )
    bulk_index = _read_json_url(SCRYFALL_BULK_INDEX_URL)
    entries = bulk_index.get("data", [])
    entry = next(
        (
            candidate
            for candidate in entries
            if isinstance(candidate, dict) and candidate.get("type") == bulk_type
        ),
        None,
    )
    if entry is None:
        raise ValidationError(f"Scryfall bulk data does not contain type {bulk_type!r}")
    return scryfall_revision_from_entry(entry)


def fetch_scryfall_snapshot(source: dict[str, Any]) -> SourceSnapshot[RecognitionRow]:
    revision = fetch_scryfall_revision(source)
    languages = {
        _required_text(language, "scryfall language") for language in source.get("languages", [])
    }

    rows: list[RecognitionRow] = []
    bulk_format = _scryfall_bulk_format(source, revision.uri)
    with _open_bulk_uri(revision.uri) as raw_stream:
        buffered_stream = (
            raw_stream
            if callable(getattr(raw_stream, "peek", None))
            else io.BufferedReader(raw_stream)
        )
        stream: BinaryIO = (
            gzip.GzipFile(fileobj=buffered_stream)
            if buffered_stream.peek(2)[:2] == _GZIP_MAGIC
            else buffered_stream
        )
        try:
            cards = (
                _iter_jsonl_objects(stream, "Scryfall JSONL")
                if bulk_format == "jsonl"
                else _iter_json_array(stream, "Scryfall JSON")
            )
            for card in cards:
                if source.get("paper_only", False) and "paper" not in card.get("games", []):
                    continue
                if languages and card.get("lang") not in languages:
                    continue
                rows.extend(normalize_scryfall_card(card))
        finally:
            if stream is not buffered_stream:
                stream.close()
            if buffered_stream is not raw_stream:
                buffered_stream.close()
    if not rows:
        raise ValidationError(
            f"Scryfall bulk type {revision.source_name!r} produced no recognition rows"
        )
    return SourceSnapshot(revision=revision, rows=tuple(rows))


def fetch_scryfall_rows(source: dict[str, Any]) -> list[RecognitionRow]:
    return list(fetch_scryfall_snapshot(source).rows)


def _normalize_bulk_uri(value: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme:
        if parsed.scheme not in {"file", "http", "https"}:
            raise ValidationError("scryfall bulk_uri must use file, http, or https")
        return value
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise ValidationError(f"Scryfall bulk file does not exist: {path}")
    return path.as_uri()


def _scryfall_bulk_format(source: Mapping[str, Any], uri: str) -> str:
    configured = source.get("bulk_format")
    if configured is not None:
        value = _required_text(configured, "scryfall bulk_format").lower()
        if value not in {"json", "jsonl"}:
            raise ValidationError("scryfall bulk_format must be 'json' or 'jsonl'")
        return value
    path = urlparse(uri).path.lower()
    if path.endswith(".gz"):
        path = path[:-3]
    if path.endswith((".jsonl", ".ndjson")):
        return "jsonl"
    if path.endswith(".json"):
        return "json"
    raise ValidationError(
        "cannot infer Scryfall bulk format; set bulk_format to 'json' or 'jsonl'"
    )


@contextmanager
def _open_bulk_uri(uri: str) -> Iterator[BinaryIO]:
    parsed = urlparse(uri)
    if parsed.scheme == "file":
        if parsed.netloc not in {"", "localhost"}:
            raise ValidationError("scryfall file URI must refer to the local machine")
        with Path(unquote(parsed.path)).open("rb") as stream:
            yield stream
        return
    request = Request(uri, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    with urlopen(request, timeout=120) as response:
        yield response


def _iter_jsonl_objects(stream: BinaryIO, label: str) -> Iterator[dict[str, Any]]:
    line_number = 0
    while raw_line := stream.readline(_MAX_JSON_VALUE_CHARS + 1):
        line_number += 1
        if len(raw_line) > _MAX_JSON_VALUE_CHARS:
            raise ValidationError(
                f"invalid {label}: line {line_number} exceeds the streaming size limit"
            )
        if not raw_line.strip():
            continue
        try:
            value = json.loads(raw_line)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValidationError(f"invalid {label} at line {line_number}: {error}") from error
        if not isinstance(value, dict):
            raise ValidationError(f"{label} line {line_number} must be an object")
        yield value


def _iter_json_array(stream: BinaryIO, label: str) -> Iterator[dict[str, Any]]:
    text = io.TextIOWrapper(stream, encoding="utf-8")
    decoder = json.JSONDecoder()
    buffer = ""
    position = 0
    started = False
    finished = False
    expect_value = True
    can_end = True
    while not finished:
        chunk = text.read(64 * 1024)
        at_eof = not chunk
        buffer = buffer[position:] + chunk
        position = 0
        while True:
            while position < len(buffer) and buffer[position].isspace():
                position += 1
            if not started:
                if position >= len(buffer):
                    break
                if buffer[position] != "[":
                    raise ValidationError(f"{label} must contain a JSON array")
                started = True
                position += 1
                continue
            if position >= len(buffer):
                break
            if not expect_value:
                if buffer[position] == "]":
                    finished = True
                    position += 1
                    break
                if buffer[position] != ",":
                    raise ValidationError(f"invalid {label}: expected ',' or ']'")
                position += 1
                expect_value = True
                can_end = False
                continue
            if buffer[position] == "]":
                if not can_end:
                    raise ValidationError(f"invalid {label}: trailing comma")
                finished = True
                position += 1
                break
            try:
                value, position = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError as error:
                if at_eof:
                    raise ValidationError(f"invalid {label}: {error}") from error
                if len(buffer) - position > _MAX_JSON_VALUE_CHARS:
                    raise ValidationError(
                        f"invalid {label}: one value exceeds the streaming size limit"
                    ) from error
                break
            if not isinstance(value, dict):
                raise ValidationError(f"{label} entries must be objects")
            yield value
            expect_value = False
            can_end = True
        if at_eof:
            break
    if not started or not finished or buffer[position:].strip():
        raise ValidationError(f"invalid or incomplete {label}")


def fetch_tcgcsv_revision() -> SourceRevision:
    updated_at = normalize_rfc3339_utc(_read_text_url(TCGCSV_LAST_UPDATED_URL).strip())
    return SourceRevision(
        source_type="tcgcsv",
        source_name="tcgplayer",
        updated_at=updated_at,
        uri=TCGCSV_LAST_UPDATED_URL,
        identity=updated_at,
    )


def _fetch_tcgcsv_category_rows(
    source: dict[str, Any],
    categories_payload: dict[str, Any] | None = None,
) -> list[RecognitionRow]:
    category_id = _non_negative_int(source.get("category_id"), "tcgcsv category_id")
    if category_id == 0:
        raise ValidationError("tcgcsv category_id must be positive")
    workers = _non_negative_int(source.get("fetch_workers", 8), "tcgcsv fetch_workers")
    if workers == 0:
        raise ValidationError("tcgcsv fetch_workers must be positive")

    category_payload = categories_payload or _read_json_url(
        "https://tcgcsv.com/tcgplayer/categories"
    )
    category = next(
        (
            item
            for item in _response_results(category_payload, "TCGCSV categories")
            if item.get("categoryId") == category_id
        ),
        None,
    )
    if category is None:
        raise ValidationError(f"TCGCSV does not contain category {category_id}")

    groups_payload = _read_json_url(f"https://tcgcsv.com/tcgplayer/{category_id}/groups")
    groups = _response_results(groups_payload, f"TCGCSV category {category_id} groups")

    def fetch_group(group: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        group_id = _non_negative_int(group.get("groupId"), "tcgcsv groupId")
        payload = _read_json_url(f"https://tcgcsv.com/tcgplayer/{category_id}/{group_id}/products")
        return group, _response_results(payload, f"TCGCSV group {group_id} products")

    rows: list[RecognitionRow] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for group, products in executor.map(fetch_group, groups):
            for product in products:
                rows.extend(
                    normalize_tcgcsv_product(
                        product,
                        group=group,
                        category=category,
                    )
                )
    if not rows:
        raise ValidationError(f"TCGCSV category {category_id} produced no recognition rows")
    return rows


def fetch_tcgcsv_snapshots(
    sources: Mapping[str, dict[str, Any]],
    *,
    expected_revision: SourceRevision | None = None,
) -> dict[str, SourceSnapshot[RecognitionRow]]:
    before = fetch_tcgcsv_revision()
    if expected_revision is not None and before != expected_revision:
        raise ValidationError("TCGCSV source revision does not match expected revision")
    categories_payload = _read_json_url("https://tcgcsv.com/tcgplayer/categories")
    rows_by_key = {
        key: _fetch_tcgcsv_category_rows(source, categories_payload)
        for key, source in sources.items()
    }
    after = fetch_tcgcsv_revision()
    if after != before:
        raise ValidationError("TCGCSV source changed while catalogs were being fetched")
    return {
        key: SourceSnapshot(revision=before, rows=tuple(rows)) for key, rows in rows_by_key.items()
    }


def fetch_tcgcsv_snapshot(source: dict[str, Any]) -> SourceSnapshot[RecognitionRow]:
    return fetch_tcgcsv_snapshots({"catalog": source})["catalog"]


def fetch_tcgcsv_rows(source: dict[str, Any]) -> list[RecognitionRow]:
    return list(fetch_tcgcsv_snapshot(source).rows)


def build_enabled_catalogs(
    *,
    config_path: Path,
    quality_overrides_path: Path = Path("config/source-quality-overrides.json"),
    previous_dir: Path,
    output_dir: Path,
    version: str | Mapping[str, str],
    allow_full_rebuild: bool = False,
    image_dirs: Sequence[Path] = (),
    cache_root: Path | None = None,
    batch_size: int = 16,
    source_rows_factory: Callable[[dict[str, Any]], list[RecognitionRow]] | None = None,
    expected_source_revisions: Mapping[str, SourceRevision] | None = None,
    scryfall_source_override: Mapping[str, Any] | None = None,
    embedder_factory: Callable[[str, int], Embedder] | None = None,
    image_loader: ImageLoader | None = None,
    skip_unchanged: bool = False,
    rebuild_landscape_embeddings: bool = False,
) -> dict[str, Any]:
    configs = [catalog for catalog in load_config(config_path) if catalog.enabled]
    if not configs:
        raise ValidationError("config does not enable any catalogs")
    embedder_factory = embedder_factory or create_embedder
    output_dir.mkdir(parents=True, exist_ok=True)
    manifests: dict[str, Path] = {}
    summaries = []
    quality_reports: dict[str, Any] = {}
    quality_rules = load_quality_rules(quality_overrides_path)
    expected_source_revisions = expected_source_revisions or {}
    snapshots: dict[str, SourceSnapshot[RecognitionRow]] = {}
    if rebuild_landscape_embeddings and cache_root is None:
        raise ValidationError(
            "rebuilding landscape embeddings requires a local image cache root"
        )
    if source_rows_factory is not None:
        for config in configs:
            revision = expected_source_revisions.get(config.key) or SourceRevision(
                source_type=str(config.source.get("type")),
                source_name=config.key,
                updated_at="2000-01-01T00:00:00Z",
                uri="memory://injected-source",
                identity="injected-test-source",
            )
            snapshots[config.key] = SourceSnapshot(
                revision=revision,
                rows=tuple(source_rows_factory(config.source)),
            )
    else:
        tcg_sources = {
            config.key: config.source for config in configs if config.source.get("type") == "tcgcsv"
        }
        if tcg_sources:
            expected_tcg = {
                expected_source_revisions[key]
                for key in tcg_sources
                if key in expected_source_revisions
            }
            if len(expected_tcg) > 1:
                raise ValidationError("configured TCGCSV catalogs have inconsistent expectations")
            snapshots.update(
                fetch_tcgcsv_snapshots(
                    tcg_sources,
                    expected_revision=next(iter(expected_tcg), None),
                )
            )
        for config in configs:
            if config.source.get("type") != "scryfall":
                continue
            source = {
                **config.source,
                **(scryfall_source_override or {}),
            }
            snapshot = fetch_scryfall_snapshot(source)
            expected = expected_source_revisions.get(config.key)
            if expected is not None and snapshot.revision != expected:
                raise ValidationError(
                    f"source revision for {config.key!r} does not match expected revision"
                )
            snapshots[config.key] = snapshot
    missing_expectations = set(expected_source_revisions).difference(
        config.key for config in configs
    )
    if missing_expectations:
        raise ValidationError(
            f"expected source revisions contain unknown catalogs: {sorted(missing_expectations)}"
        )

    for config in configs:
        source_type = config.source.get("type")
        if source_type not in {"scryfall", "tcgcsv"}:
            raise ValidationError(f"unsupported source type {source_type!r}")
        previous_manifest = previous_dir / manifest_filename_for_catalog(config.key)
        previous: CatalogBuild | None = None
        previous_descriptor = None
        previous_embedding_model = None
        seed_embeddings = None
        seed_fingerprints: dict[str, str] | None = None
        seed_label = config.key
        seed_inference_limit = config.max_changed_rows
        if previous_manifest.exists():
            previous = load_catalog_build(previous_manifest, asset_dir=previous_dir)
            previous_descriptor = previous.manifest.descriptor
            previous_embedding_model = previous.manifest.embedding_model
            if previous.manifest.descriptor != config.descriptor:
                old = previous.manifest.descriptor
                new = config.descriptor
                if (
                    old.game != new.game
                    or old.source != new.source
                    or old.result_identifier != new.result_identifier
                    or previous.manifest.embedding_model != config.embedding_model
                ):
                    raise ValidationError(
                        f"catalog {config.key!r} changed incompatible descriptor identity"
                    )
                seed_embeddings = dict(
                    zip(
                        (row.key for row in previous.rows),
                        previous.embeddings,
                        strict=True,
                    )
                )
                seed_fingerprints = {row.key: row.image_fingerprint for row in previous.rows}
                previous = None
        elif config.seed_required and not allow_full_rebuild:
            raise ValidationError(
                f"catalog {config.key!r} requires a seed release; "
                "run locally with --allow-full-rebuild for the first build"
            )
        if rebuild_landscape_embeddings and previous is None:
            raise ValidationError(
                f"catalog {config.key!r} needs an existing builder state for "
                "the landscape embedding rebuild"
            )

        snapshot = snapshots[config.key]
        rows = list(snapshot.rows)
        quality_result = apply_quality_rules(
            rows,
            source_type=str(source_type),
            rules=quality_rules,
        )
        rows = list(quality_result.rows)
        quality_reports[config.key] = quality_result.report()
        quality_reports[config.key]["source_revision"] = snapshot.revision.to_dict()
        if source_type == "scryfall" and previous is not None:
            rows = list(_preserve_recent_scryfall_images(rows, previous.rows))
        if previous is not None:
            _check_image_change_budget(config, rows, previous)
        if (
            rebuild_landscape_embeddings
            and source_type == "scryfall"
            and cache_root is not None
            and previous is not None
        ):
            previous_fingerprints = {row.key: row.image_fingerprint for row in previous.rows}
            changed_rows = [
                row for row in rows if previous_fingerprints.get(row.key) != row.image_fingerprint
            ]
            if changed_rows:
                scryfall_cache = ScryfallImageCache(
                    cache_root,
                    rows,
                    previous_image_urls={row.key: row.image_url for row in previous.rows},
                )
                for row in changed_rows:
                    if not scryfall_cache.is_current(row):
                        image = scryfall_cache(row.image_url)
                        image.close()
        unavailable_keys: set[str] = set()
        if source_type == "tcgcsv" and cache_root is not None:
            availability_cache = TCGplayerImageCache(cache_root, rows)
            unavailable_keys = {
                row.key for row in rows if availability_cache.is_temporarily_unavailable(row)
            }
            rows = [row for row in rows if row.key not in unavailable_keys]
            previous_fingerprints = (
                {}
                if previous is None
                else {row.key: row.image_fingerprint for row in previous.rows}
            )
            refresh_rows = [
                row
                for row in rows
                if previous_fingerprints.get(row.key) != row.image_fingerprint
                or (rebuild_landscape_embeddings and not availability_cache.is_cached(row))
            ]
            if refresh_rows:
                refresh_cache = TCGplayerImageCache(
                    cache_root,
                    rows,
                    refresh_urls=(row.image_url for row in refresh_rows),
                )
                newly_unavailable = refresh_tcgplayer_images(
                    refresh_rows,
                    refresh_cache,
                    workers=_non_negative_int(
                        config.source.get("image_workers", 8),
                        f"catalog {config.key!r} image_workers",
                    ),
                    catalog_key=config.key,
                )
                unavailable_keys.update(newly_unavailable)
                rows = [row for row in rows if row.key not in newly_unavailable]
            quality_reports[config.key]["source_unavailable_rows"] = len(unavailable_keys)
        landscape_keys: set[str] = set()
        if rebuild_landscape_embeddings:
            landscape_keys = _landscape_row_keys(
                rows,
                cache_root=cache_root,
                previous_rows=previous.rows if previous is not None else (),
            )
            quality_reports[config.key]["landscape_rows_rebuilt"] = len(landscape_keys)
        if seed_embeddings is not None:
            reusable_keys = {
                row.key
                for row in rows
                if seed_fingerprints is not None
                and seed_fingerprints.get(row.key) == row.image_fingerprint
            }
            missing_seed_keys = [row.key for row in rows if row.key not in reusable_keys]
            if len(missing_seed_keys) > seed_inference_limit:
                raise ValidationError(
                    f"catalog {config.key!r} is missing {len(missing_seed_keys):,} "
                    f"embedding(s) from seed catalog {seed_label!r}, exceeding "
                    f"its limit of {seed_inference_limit:,}; "
                    f"examples: {missing_seed_keys[:3]}"
                )
            seed_embeddings = {
                key: embedding for key, embedding in seed_embeddings.items() if key in reusable_keys
            }
        if previous is not None:
            _check_image_change_budget(config, rows, previous, force_embed_keys=landscape_keys)
            if (
                skip_unchanged
                and not landscape_keys
                and previous.manifest.descriptor == config.descriptor
                and previous.manifest.embedding_model == config.embedding_model
                and _rows_match_previous(rows, previous)
            ):
                summaries.append(
                    {
                        "catalog_key": config.key,
                        "rows": previous.manifest.rows,
                        "delta_operations": 0,
                        "metadata_delta_operations": 0,
                        "seed_embeddings_reused": 0,
                        "seed_embeddings_computed": 0,
                        "changed": False,
                        "quality_excluded_rows": len(quality_result.findings),
                        "source_unavailable_rows": len(unavailable_keys),
                        "source_revision": snapshot.revision.to_dict(),
                    }
                )
                continue
        if image_loader is not None:
            effective_image_loader = image_loader
        elif cache_root is not None:
            if source_type == "scryfall":
                previous_image_urls = (
                    {}
                    if previous is None
                    else {row.key: row.image_url for row in previous.rows}
                )
                effective_image_loader = ScryfallImageCache(
                    cache_root,
                    rows,
                    previous_image_urls=previous_image_urls,
                )
            elif source_type == "tcgcsv":
                effective_image_loader = TCGplayerImageCache(cache_root, rows)
            else:
                raise AssertionError(f"unsupported source type {source_type!r}")
        else:
            fallback_loader = (
                tcgplayer_network_image_loader if source_type == "tcgcsv" else default_image_loader
            )
            effective_image_loader = local_first_image_loader(
                rows,
                image_dirs,
                fallback_loader=fallback_loader,
            )
        build = build_catalog(
            rows,
            embedder=embedder_factory(config.embedding_model, batch_size),
            output_dir=output_dir,
            catalog_key=config.key,
            version=_version_for_catalog(version, config.key),
            embedding_model=config.embedding_model,
            source_revision=snapshot.revision,
            descriptor=config.descriptor,
            seed_embeddings=seed_embeddings,
            previous_build=previous,
            image_loader=effective_image_loader,
            batch_size=batch_size,
            force_embed_keys=landscape_keys,
        )
        manifest_path = output_dir / manifest_filename_for_catalog(config.key)
        validate_artifacts(
            manifest_path,
            asset_dir=output_dir,
            previous_build=previous,
        )
        manifests[config.key] = manifest_path
        summaries.append(
            {
                "catalog_key": config.key,
                "rows": build.manifest.rows,
                "delta_operations": build.manifest.delta.operations,
                "metadata_delta_operations": build.manifest.delta.metadata_operations,
                "seed_embeddings_reused": (
                    0 if seed_embeddings is None else len(rows) - len(missing_seed_keys)
                ),
                "seed_embeddings_computed": (
                    0 if seed_embeddings is None else len(missing_seed_keys)
                ),
                "changed": previous is None
                or previous_descriptor != config.descriptor
                or previous_embedding_model != config.embedding_model
                or previous.manifest.source_revision != snapshot.revision
                or build.manifest.delta.operations > 0
                or build.manifest.delta.metadata_operations > 0,
                "quality_excluded_rows": len(quality_result.findings),
                "source_unavailable_rows": len(unavailable_keys),
                "source_revision": snapshot.revision.to_dict(),
            }
        )

    source_updated_at = max_source_updated_at(
        snapshot.revision for snapshot in snapshots.values()
    )
    if isinstance(version, str) and manifests:
        index_path = output_dir / "catalog-index-v2.json"
        source_updated_at = write_catalog_index(index_path, version, manifests).source_updated_at
    summary = {
        "version": version if isinstance(version, str) else dict(sorted(version.items())),
        "source_updated_at": source_updated_at,
        "changed": any(item["changed"] for item in summaries),
        "catalogs": summaries,
        "quality_excluded_rows": sum(
            report["excluded_rows"] for report in quality_reports.values()
        ),
    }
    (output_dir / "update-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "quality-report.json").write_text(
        json.dumps(
            {"version": version, "catalogs": quality_reports},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return summary


def create_embedder(embedding_model: str, batch_size: int) -> Embedder:
    if embedding_model != MILO1_MODEL_ID:
        raise ValidationError(f"unsupported embedding model {embedding_model!r}")
    try:
        from collector_vision import NeuralEmbedder
    except ImportError as error:
        raise RuntimeError(
            "Catalog updates require CollectorVision and exactly one ONNX Runtime backend"
        ) from error
    provider = os.environ.get("COLLECTORVISION_PROVIDER", "auto")
    return NeuralEmbedder(
        family="milo",
        version="1.0.0",
        batch_size=batch_size,
        provider=provider,
    ).embed


def local_first_image_loader(
    rows: Iterable[RecognitionRow],
    image_dirs: Sequence[Path],
    *,
    fallback_loader: ImageLoader = default_image_loader,
) -> ImageLoader:
    roots = [root.resolve() for root in image_dirs]
    if not roots:
        return fallback_loader
    files_by_stem: dict[str, Path] = {}
    for root in roots:
        if not root.is_dir():
            raise ValidationError(f"image cache directory does not exist: {root}")
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                files_by_stem.setdefault(path.stem, path)

    url_to_path: dict[str, Path] = {}
    for row in rows:
        primary = _row_source_id(row)
        candidates = (
            [f"{primary}_back", f"{primary}_{row.face_index}", primary]
            if row.face_index > 0
            else [primary, f"{primary}_front", f"{primary}_0"]
        )
        local_path = next(
            (files_by_stem[name] for name in candidates if name in files_by_stem),
            None,
        )
        if local_path is not None:
            url_to_path[row.image_url] = local_path

    def load(image_url: str) -> Image.Image:
        local_path = url_to_path.get(image_url)
        if local_path is None:
            return fallback_loader(image_url)
        with Image.open(local_path) as image:
            loaded = image.convert("RGB")
            loaded.load()
        return loaded

    return load


def _row_source_id(row: RecognitionRow) -> str:
    if row.provider == "scryfall":
        return _canonical_uuid(row.id, row.key)
    if row.provider == "tcgplayer":
        return _positive_decimal_id(row.id, row.key)
    raise ValidationError(f"row {row.key!r} has no supported source image identifier")


def _canonical_uuid(value: str, row_key: str) -> str:
    try:
        canonical = str(UUID(value))
    except ValueError as error:
        raise ValidationError(f"row {row_key!r} has an invalid Scryfall card ID") from error
    if value.lower() != canonical:
        raise ValidationError(f"row {row_key!r} has a non-canonical Scryfall card ID")
    return canonical


def _positive_decimal_id(value: str, row_key: str) -> str:
    if not value.isascii() or not value.isdecimal() or int(value) <= 0:
        raise ValidationError(f"row {row_key!r} has an invalid TCGplayer product ID")
    return str(int(value))


def tcgplayer_network_image_loader(image_url: str) -> Image.Image:
    payload = _download_tcgplayer_image(image_url)
    with Image.open(io.BytesIO(payload)) as image:
        loaded = image.convert("RGB")
        loaded.load()
    return loaded


def refresh_tcgplayer_images(
    rows: Sequence[RecognitionRow],
    image_cache: TCGplayerImageCache,
    *,
    workers: int,
    catalog_key: str,
) -> set[str]:
    if workers <= 0:
        raise ValidationError("image workers must be positive")
    unavailable_keys: set[str] = set()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(image_cache, row.image_url): row for row in rows}
        try:
            for future in as_completed(futures):
                row = futures[future]
                try:
                    image = future.result()
                except TCGplayerImageUnavailable:
                    unavailable_keys.add(row.key)
                    continue
                image.close()
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    if unavailable_keys:
        print(
            f"{catalog_key}: excluding {len(unavailable_keys):,} unavailable source images",
            flush=True,
        )
    return unavailable_keys


class ScryfallImageCache:
    def __init__(
        self,
        cache_root: Path,
        rows: Iterable[RecognitionRow],
        *,
        previous_image_urls: Mapping[str, str] | None = None,
        force_refresh_legacy_png_urls: Iterable[str] = (),
    ) -> None:
        self.images_root = _resolve_scryfall_images_root(cache_root)
        previous_image_urls = previous_image_urls or {}
        force_refresh_legacy_png_urls = frozenset(force_refresh_legacy_png_urls)
        entries_by_url: dict[str, list[tuple[Path, Path | None, int]]] = defaultdict(list)
        for row in rows:
            current_path = self.path_for_row(row)
            legacy_png_path = self._legacy_png_path(row)
            previous_url = previous_image_urls.get(row.key)
            revision = scryfall_image_revision(row.image_url)
            allow_legacy_png = (
                current_path.suffix == ".webp"
                and row.image_url not in force_refresh_legacy_png_urls
                and (
                    previous_url is None
                    or previous_url == row.image_url
                    or _is_legacy_scryfall_png_url(previous_url)
                )
            )
            fallback_path = legacy_png_path if allow_legacy_png else None
            if current_path.suffix == ".png":
                fallback_path = (
                    self.images_root
                    / "display"
                    / current_path.relative_to(self.images_root / "png").with_suffix(".webp")
                )
            entries_by_url[row.image_url].append(
                (
                    current_path,
                    fallback_path,
                    revision,
                )
            )
        self._entries = {
            image_url: tuple(entries) for image_url, entries in entries_by_url.items()
        }

    def path_for_row(self, row: RecognitionRow) -> Path:
        face = "back" if row.face_index > 0 else "front"
        card_id = _canonical_uuid(row.id, row.key)
        image_format, suffix = _scryfall_image_format(row.image_url)
        return (
            self.images_root
            / image_format
            / face
            / card_id[0]
            / card_id[1]
            / f"{card_id}{suffix}"
        )

    def _legacy_png_path(self, row: RecognitionRow) -> Path:
        face = "back" if row.face_index > 0 else "front"
        card_id = _canonical_uuid(row.id, row.key)
        return self.images_root / "png" / face / card_id[0] / card_id[1] / f"{card_id}.png"

    def is_current(self, row: RecognitionRow) -> bool:
        return any(
            self._cached_scryfall_path(current_path, legacy_png_path, revision) is not None
            for current_path, legacy_png_path, revision in self._entries[row.image_url]
        )

    def __call__(self, image_url: str) -> Image.Image:
        try:
            entries = self._entries[image_url]
        except KeyError as error:
            raise ValidationError(
                f"image URL is not part of this Scryfall build: {image_url}"
            ) from error
        for current_path, legacy_png_path, revision in entries:
            cached_path = self._cached_scryfall_path(
                current_path,
                legacy_png_path,
                revision,
            )
            if cached_path is not None:
                try:
                    return _open_rgb_image(cached_path)
                except (OSError, SyntaxError) as error:
                    print(
                        f"Unreadable cached Scryfall image {cached_path}: {error}; "
                        "downloading again",
                        flush=True,
                    )

        request = Request(
            image_url,
            headers={"User-Agent": USER_AGENT, "Accept": "image/*"},
        )
        with urlopen(request, timeout=60) as response:
            payload = response.read()
        with Image.open(io.BytesIO(payload)) as image:
            image.verify()

        path, _, revision = entries[0]
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
        try:
            temporary.write_bytes(payload)
            os.replace(temporary, path)
            if revision:
                os.utime(path, (revision, revision))
        finally:
            temporary.unlink(missing_ok=True)
        return _open_rgb_image(path)

    @staticmethod
    def _cached_scryfall_path(
        current_path: Path,
        fallback_path: Path | None,
        revision: int,
    ) -> Path | None:
        if current_path.is_file() and (
            revision == 0 or abs(current_path.stat().st_mtime - revision) < 1.0
        ):
            return current_path
        if (
            fallback_path is not None
            and fallback_path.is_file()
            and (
                revision == 0
                or (
                    abs(fallback_path.stat().st_mtime - revision) < 1.0
                    if fallback_path.suffix == ".webp"
                    else revision - int(fallback_path.stat().st_mtime)
                    <= MAX_SCRYFALL_IMAGE_REVISION_GAP_SECONDS
                )
            )
        ):
            return fallback_path
        return None


def _download_tcgplayer_image(image_url: str, attempts: int = 6) -> bytes:
    candidate_urls = [image_url]
    if match := re.search(r"_(\d+)_in_", image_url):
        image_number = int(match.group(1))
        candidate_urls.append(
            f"{image_url[: match.start(1)]}{image_number + 1}{image_url[match.end(1) :]}"
        )
    elif "_in_" in image_url:
        candidate_urls.append(image_url.replace("_in_", "_1_in_", 1))
    last_error: HTTPError | URLError | None = None
    for attempt in range(attempts):
        candidate_errors: list[HTTPError | URLError] = []
        for candidate_url in candidate_urls:
            request = Request(
                candidate_url,
                headers={"User-Agent": USER_AGENT, "Accept": "image/*"},
            )
            try:
                with urlopen(request, timeout=60) as response:
                    return response.read()
            except HTTPError as error:
                last_error = error
                candidate_errors.append(error)
                retryable = error.code in {403, 408, 429} or error.code >= 500
                if not retryable:
                    raise ValidationError(
                        f"failed to download TCGplayer image {candidate_url}: HTTP {error.code}"
                    ) from error
            except URLError as error:
                last_error = error
                candidate_errors.append(error)
        if candidate_errors and all(
            isinstance(error, HTTPError) and error.code in {403, 404} for error in candidate_errors
        ):
            raise TCGplayerImageUnavailable(
                f"TCGplayer has no available image variant for {image_url}"
            ) from last_error
        time.sleep(min(2**attempt, 30))
    if isinstance(last_error, HTTPError):
        detail = f"HTTP {last_error.code}"
    else:
        detail = str(last_error.reason) if last_error is not None else "unknown error"
    raise ValidationError(
        f"failed to download TCGplayer image variants for {image_url}: {detail}"
    ) from last_error


class TCGplayerImageCache:
    def __init__(
        self,
        cache_root: Path,
        rows: Iterable[RecognitionRow],
        *,
        refresh_urls: Iterable[str] = (),
    ) -> None:
        self.images_root = _resolve_tcgplayer_images_root(cache_root)
        self._entries = {row.image_url: self.path_for_row(row) for row in rows}
        self._refresh_urls = frozenset(refresh_urls)

    def path_for_row(self, row: RecognitionRow) -> Path:
        product_id = _positive_decimal_id(row.id, row.key)
        suffix = "" if row.face_index == 0 else f"_{row.face_index}"
        return self.images_root / product_id[0] / product_id[1] / f"{product_id}{suffix}.jpg"

    def is_cached(self, row: RecognitionRow) -> bool:
        return _is_valid_image_file(self.path_for_row(row))

    def is_temporarily_unavailable(self, row: RecognitionRow) -> bool:
        marker = _unavailable_marker(self.path_for_row(row))
        return marker.is_file() and time.time() - marker.stat().st_mtime < 86400

    def __call__(self, image_url: str) -> Image.Image:
        try:
            path = self._entries[image_url]
        except KeyError as error:
            raise ValidationError(
                f"image URL is not part of this TCGplayer build: {image_url}"
            ) from error
        if _is_valid_image_file(path) and image_url not in self._refresh_urls:
            return _open_rgb_image(path)

        try:
            payload = _download_tcgplayer_image(image_url)
        except TCGplayerImageUnavailable:
            marker = _unavailable_marker(path)
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
            raise
        with Image.open(io.BytesIO(payload)) as image:
            image.verify()

        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
        try:
            temporary.write_bytes(payload)
            os.replace(temporary, path)
            _unavailable_marker(path).unlink(missing_ok=True)
        finally:
            temporary.unlink(missing_ok=True)
        return _open_rgb_image(path)


def scryfall_image_revision(image_url: str) -> int:
    query = urlparse(image_url).query
    return int(query) if query.isdecimal() else 0


def _scryfall_image_format(image_url: str) -> tuple[str, str]:
    path = Path(urlparse(image_url).path)
    parts = path.parts
    if len(parts) < 5:
        raise ValidationError(f"unsupported Scryfall image URL: {image_url}")
    image_format = parts[-5]
    suffix = path.suffix.lower()
    expected_suffixes = {
        "display": ".webp",
        "grid": ".webp",
        "png": ".png",
        "large": ".jpg",
        "normal": ".jpg",
    }
    if expected_suffixes.get(image_format) != suffix:
        raise ValidationError(f"unsupported Scryfall image URL: {image_url}")
    return image_format, suffix


def _is_legacy_scryfall_png_url(image_url: str) -> bool:
    try:
        return _scryfall_image_format(image_url) == ("png", ".png")
    except ValidationError:
        return urlparse(image_url).netloc == "errors.scryfall.com"


def _resolve_scryfall_images_root(cache_root: Path) -> Path:
    root = cache_root.expanduser().resolve()
    canonical = root / "scryfall" / "images"
    candidates = [
        canonical,
        root / "images",
        root,
    ]
    for candidate in candidates:
        if any(
            (candidate / image_format).is_dir()
            for image_format in ("display", "grid", "png", "large", "normal")
        ):
            return candidate
    canonical.mkdir(parents=True, exist_ok=True)
    return canonical


def _resolve_tcgplayer_images_root(cache_root: Path) -> Path:
    root = cache_root.expanduser().resolve()
    canonical = root / "tcgplayer" / "images" / "product"
    candidates = [
        canonical,
        root / "images" / "product",
        root / "product",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    canonical.mkdir(parents=True, exist_ok=True)
    return canonical


def _open_rgb_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        loaded = image.convert("RGB")
        loaded.load()
    return loaded


def _image_dimensions(path: Path) -> tuple[int, int] | None:
    if not path.is_file():
        return None
    try:
        with Image.open(path) as image:
            return image.size
    except (OSError, SyntaxError):
        return None


def _landscape_row_keys(
    rows: Sequence[RecognitionRow],
    *,
    cache_root: Path | None,
    previous_rows: Sequence[RecognitionRow],
) -> set[str]:
    if cache_root is None:
        raise ValidationError("landscape detection requires a local image cache root")
    previous_image_urls = {row.key: row.image_url for row in previous_rows}
    scryfall_rows = [row for row in rows if row.provider == "scryfall"]
    tcgplayer_rows = [row for row in rows if row.provider == "tcgplayer"]
    scryfall_cache = (
        ScryfallImageCache(
            cache_root,
            scryfall_rows,
            previous_image_urls=previous_image_urls,
        )
        if scryfall_rows
        else None
    )
    tcgplayer_cache = TCGplayerImageCache(cache_root, tcgplayer_rows) if tcgplayer_rows else None
    landscape_keys: set[str] = set()
    for row in rows:
        if row.provider == "scryfall":
            if scryfall_cache is None:
                raise AssertionError("Scryfall cache was not initialized")
            cached_paths = (
                ScryfallImageCache._cached_scryfall_path(current, legacy, revision) or current
                for current, legacy, revision in scryfall_cache._entries[row.image_url]
            )
            dimensions = next(
                (
                    value
                    for path in cached_paths
                    if path is not None and (value := _image_dimensions(path)) is not None
                ),
                None,
            )
        elif row.provider == "tcgplayer":
            if tcgplayer_cache is None:
                raise AssertionError("TCGplayer cache was not initialized")
            dimensions = _image_dimensions(tcgplayer_cache.path_for_row(row))
        else:
            raise ValidationError(
                f"unsupported image provider {row.provider!r} for landscape detection"
            )
        if dimensions is None:
            raise ValidationError(
                f"image for {row.key!r} is missing from the local cache; "
                "refresh the source image cache before rebuilding landscape embeddings"
            )
        if dimensions[0] > dimensions[1]:
            landscape_keys.add(row.key)
    return landscape_keys


def _is_valid_image_file(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with Image.open(path) as image:
            image.verify()
    except (OSError, SyntaxError):
        return False
    return True


def _unavailable_marker(path: Path) -> Path:
    return path.with_suffix(f"{path.suffix}.unavailable")


def _read_metadata_url(url: str, accept: str) -> bytes:
    request = Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": accept},
    )
    delays = (2, 4)
    for attempt in range(len(delays) + 1):
        try:
            with urlopen(request, timeout=30) as response:
                return response.read()
        except (OSError, IncompleteRead) as error:
            if isinstance(error, HTTPError):
                retryable = (
                    error.code in {500, 502, 503, 504}
                    and (error.headers is None or error.headers.get("Retry-After") is None)
                )
                error.close()
            else:
                reason = error.reason if isinstance(error, URLError) else error
                retryable = isinstance(reason, (TimeoutError, ConnectionError, IncompleteRead))
            if not retryable or attempt == len(delays):
                raise
            delay = delays[attempt]
            print(
                f"Metadata request to {url} failed: {error}; retrying in {delay}s",
                file=sys.stderr,
            )
            time.sleep(delay)
    raise AssertionError("metadata request retry loop exhausted")


def _read_json_url(url: str) -> dict[str, Any]:
    payload = json.loads(_read_metadata_url(url, "application/json"))
    if not isinstance(payload, dict):
        raise ValidationError(f"expected a JSON object from {url}")
    return payload


def _read_text_url(url: str) -> str:
    return _read_metadata_url(url, "text/plain").decode("utf-8")


def _response_results(payload: dict[str, Any], source_name: str) -> list[dict[str, Any]]:
    if payload.get("success") is not True:
        raise ValidationError(f"{source_name} request failed: {payload.get('errors', [])}")
    results = payload.get("results")
    if not isinstance(results, list) or any(not isinstance(item, dict) for item in results):
        raise ValidationError(f"{source_name} results must be a list of objects")
    return results


def _count_changed_image_rows(
    rows: Sequence[RecognitionRow],
    previous: CatalogBuild,
    *,
    force_embed_keys: Iterable[str] = (),
) -> int:
    previous_fingerprints = {row.key: row.image_fingerprint for row in previous.rows}
    forced_keys = frozenset(force_embed_keys)
    changed_or_added = sum(
        row.key in forced_keys or previous_fingerprints.get(row.key) != row.image_fingerprint
        for row in rows
    )
    current_keys = {row.key for row in rows}
    removed = len(set(previous_fingerprints).difference(current_keys))
    return changed_or_added + removed


def _check_image_change_budget(
    config: CatalogConfig,
    rows: Sequence[RecognitionRow],
    previous: CatalogBuild,
    *,
    force_embed_keys: Iterable[str] = (),
) -> None:
    changed_rows = _count_changed_image_rows(rows, previous, force_embed_keys=force_embed_keys)
    if changed_rows > config.max_changed_rows:
        raise ValidationError(
            f"catalog {config.key!r} has {changed_rows:,} image changes, exceeding "
            f"its safety limit of {config.max_changed_rows:,}; run a reviewed local rebuild"
        )


def _preserve_recent_scryfall_images(
    current_rows: Sequence[RecognitionRow],
    previous_rows: Sequence[RecognitionRow],
) -> tuple[RecognitionRow, ...]:
    previous_by_key = {row.key: row for row in previous_rows}
    preserved_rows: list[RecognitionRow] = []
    for current_row in current_rows:
        previous_row = previous_by_key.get(current_row.key)
        if (
            previous_row is not None
            and _is_legacy_scryfall_png_url(previous_row.image_url)
            and Path(urlparse(current_row.image_url).path).suffix.lower() == ".webp"
            and scryfall_image_revision(current_row.image_url)
            - scryfall_image_revision(previous_row.image_url)
            <= MAX_SCRYFALL_IMAGE_REVISION_GAP_SECONDS
        ):
            current_row = replace(
                current_row,
                image_url=previous_row.image_url,
                image_fingerprint=previous_row.image_fingerprint,
            )
        preserved_rows.append(current_row)
    return tuple(preserved_rows)


def load_previous_image_state(
    builds_root: Path,
    *,
    descriptor: Mapping[str, Any],
) -> dict[str, tuple[str, str]]:
    candidates: list[tuple[Path, Mapping[str, Any]]] = []
    for manifest_path in builds_root.rglob("*.manifest.json"):
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if payload.get("descriptor") != descriptor:
            continue
        assets = payload.get("assets")
        if not isinstance(assets, Mapping):
            continue
        identifiers = assets.get("identifiers")
        states = assets.get("state_rows")
        if not isinstance(identifiers, Mapping) or not isinstance(states, Mapping):
            continue
        identifiers_path = manifest_path.parent / str(identifiers.get("filename", ""))
        states_path = manifest_path.parent / str(states.get("filename", ""))
        if identifiers_path.is_file() and states_path.is_file():
            candidates.append((manifest_path, payload))
    if len(candidates) != 1:
        raise ValidationError(
            f"expected one previous build for descriptor {dict(descriptor)!r}, "
            f"found {len(candidates)} under {builds_root}"
        )
    manifest_path, payload = candidates[0]
    assets = payload["assets"]
    identifiers_path = manifest_path.parent / assets["identifiers"]["filename"]
    states_path = manifest_path.parent / assets["state_rows"]["filename"]
    provider = str(descriptor["source"])
    state_by_key: dict[str, tuple[str, str]] = {}
    with gzip.open(identifiers_path, "rt", encoding="utf-8") as identifiers_file, gzip.open(
        states_path,
        "rt",
        encoding="utf-8",
    ) as states_file:
        for identifier_line, state_line in zip(
            identifiers_file,
            states_file,
            strict=True,
        ):
            identifier = json.loads(identifier_line)
            state = json.loads(state_line)
            key = catalog_row_key(
                provider,
                str(identifier["id"]),
                int(identifier.get("face_index", 0)),
            )
            state_by_key[key] = (
                str(state["image_url"]),
                str(state["image_fingerprint"]),
            )
    return state_by_key


def _required_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{name} must be a non-empty string")
    return value.strip()


def _version_for_catalog(version: str | Mapping[str, str], catalog_key: str) -> str:
    if isinstance(version, str):
        return _required_text(version, "version")
    if set(version) == set():
        raise ValidationError("catalog versions must not be empty")
    try:
        value = version[catalog_key]
    except KeyError as error:
        raise ValidationError(f"catalog versions are missing {catalog_key!r}") from error
    return _required_text(value, f"catalog version for {catalog_key!r}")


def _rows_match_previous(rows: Sequence[RecognitionRow], previous: CatalogBuild) -> bool:
    if len(rows) != len(previous.rows):
        return False

    def signatures(values: Sequence[RecognitionRow]) -> dict[str, tuple[Any, ...]]:
        return {
            row.key: (
                row.minimal_record(),
                row.state_record(),
                row.metadata,
            )
            for row in values
        }

    return signatures(rows) == signatures(previous.rows)


def _non_negative_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValidationError(f"{name} must be a non-negative integer")
    return value


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/catalogs.json"))
    parser.add_argument(
        "--quality-overrides",
        type=Path,
        default=Path("config/source-quality-overrides.json"),
    )
    parser.add_argument("--previous-dir", type=Path, default=Path("release-cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("release"))
    parser.add_argument("--version", required=True)
    parser.add_argument("--allow-full-rebuild", action="store_true")
    parser.add_argument("--image-dir", type=Path, action="append", default=[])
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--rebuild-landscape-embeddings",
        action="store_true",
        help="Re-embed cached landscape images as a one-time portrait-normalization migration",
    )
    parser.add_argument(
        "--expected-source-revisions",
        type=Path,
        help="Source-status JSON captured before choosing the release version",
    )
    parser.add_argument(
        "--scryfall-bulk-uri",
        help="Archived Scryfall .json[.gz] or .jsonl[.gz] file path or URL",
    )
    parser.add_argument(
        "--scryfall-bulk-updated-at",
        help="RFC3339 source timestamp required with --scryfall-bulk-uri",
    )
    parser.add_argument(
        "--scryfall-bulk-identity",
        help="Optional stable identity recorded in source provenance",
    )
    parser.add_argument(
        "--scryfall-bulk-format",
        choices=("json", "jsonl"),
        help="Override format inference for an archived Scryfall file",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    scryfall_source_override = _scryfall_source_override(args)
    expected_revisions: dict[str, SourceRevision] = {}
    if args.expected_source_revisions is not None:
        payload = json.loads(args.expected_source_revisions.read_text(encoding="utf-8"))
        checked_at = payload.get("checked_at")
        if not isinstance(checked_at, str):
            raise ValidationError("expected source revisions checked_at must be a string")
        raw_catalogs = payload.get("catalogs")
        if not isinstance(raw_catalogs, dict):
            raise ValidationError("expected source revisions catalogs must be an object")
        expected_revisions = {
            str(key): SourceRevision.from_dict(value) for key, value in raw_catalogs.items()
        }
        enabled_keys = {config.key for config in load_config(args.config) if config.enabled}
        if set(expected_revisions) != enabled_keys:
            raise ValidationError(
                "expected source revision catalogs must exactly match enabled catalogs"
            )
    summary = build_enabled_catalogs(
        config_path=args.config,
        quality_overrides_path=args.quality_overrides,
        previous_dir=args.previous_dir,
        output_dir=args.output_dir,
        version=args.version,
        allow_full_rebuild=args.allow_full_rebuild,
        image_dirs=args.image_dir,
        cache_root=args.cache_root,
        batch_size=args.batch_size,
        expected_source_revisions=expected_revisions,
        scryfall_source_override=scryfall_source_override,
        rebuild_landscape_embeddings=args.rebuild_landscape_embeddings,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _scryfall_source_override(args: argparse.Namespace) -> dict[str, str] | None:
    if args.scryfall_bulk_uri is None:
        if any(
            value is not None
            for value in (
                args.scryfall_bulk_updated_at,
                args.scryfall_bulk_identity,
                args.scryfall_bulk_format,
            )
        ):
            raise ValidationError("Scryfall bulk options require --scryfall-bulk-uri")
        return None
    if args.scryfall_bulk_updated_at is None:
        raise ValidationError("--scryfall-bulk-updated-at is required with --scryfall-bulk-uri")
    override = {
        "bulk_uri": args.scryfall_bulk_uri,
        "bulk_updated_at": args.scryfall_bulk_updated_at,
    }
    if args.scryfall_bulk_identity is not None:
        override["bulk_identity"] = args.scryfall_bulk_identity
    if args.scryfall_bulk_format is not None:
        override["bulk_format"] = args.scryfall_bulk_format
    return override


if __name__ == "__main__":
    raise SystemExit(main())
