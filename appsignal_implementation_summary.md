# AppSignal APM Implementation Summary — MediaSearchMCP

## Overview

AppSignal APM integrated into the Local Media Search MCP server for performance monitoring, traceability tracking, and error reporting with severity classification. Deployed on Hugging Face Space: https://mugdhav-mediasearchmcp.hf.space

## Dependencies Added

```
# requirements.txt
appsignal
opentelemetry-instrumentation-starlette
```

## Configuration (app.py)

Inline configuration — no `__appsignal__.py` file. `load_dotenv()` runs first so `.env` keys are available locally. Auto-discovery via `__appsignal__.py` was unreliable on HF Spaces (the `active` option defaults to `false`, and silent auto-discovery failure means no data gets reported). Inline configuration with explicit `os.getenv()` reads eliminates this dependency.

```python
from appsignal import Appsignal, set_category, send_error, send_error_with_context, set_params, set_gauge, increment_counter
from opentelemetry.instrumentation.starlette import StarletteInstrumentor
from opentelemetry import trace

appsignal_client = Appsignal(
    active=True,
    name="MediaSearchMCP",
    push_api_key=os.getenv("APPSIGNAL_PUSH_API_KEY", ""),
    environment=os.getenv("APPSIGNAL_APP_ENV", "development"),
    enable_host_metrics=True,
)
appsignal_client.start()
```

Starlette instrumentation applied to Gradio's internal app instance before launch (per AppSignal docs — uses `instrument_app(app)` on the specific instance, not global `instrument()`):

```python
StarletteInstrumentor().instrument_app(demo.app)
```

## HF Space Secrets

| Secret | Value |
|---|---|
| `APPSIGNAL_PUSH_API_KEY` | AppSignal push API key |
| `APPSIGNAL_APP_ENV` | `production` |

## Files Modified

| File | Changes |
|---|---|
| `requirements.txt` | Added `appsignal`, `opentelemetry-instrumentation-starlette` |
| `app.py` | Inline AppSignal config, Starlette instrumentation on `demo.app`, custom spans + metrics on 4 MCP tools, `send_error_with_context()` with severity tags in all exception handlers + validation checks |
| `ai_indexer.py` | OpenTelemetry tracer + `send_error_with_context()` / `set_params()` imports, custom spans on `search()`, `get_image_embedding()`, `index_local_directory()`, severity-tagged error reporting in all 7 exception handlers |

## Traceability Tracking — OpenTelemetry Spans

### app.py — MCP Tool Functions

| Span Name | Function | Attributes |
|---|---|---|
| `semantic_search` | `semantic_search()` | `search.query`, `search.media_type`, `search.top_k`, `search.result_count` |
| `get_media_details` | `get_media_details()` | `media.file_path`, `media.type` |
| `reindex_media` | `reindex_media()` | `reindex.force`, `reindex.file_count` |
| `get_index_stats` | `get_index_stats()` | `stats.total_files`, `stats.images`, `stats.videos` |

Each span also calls `set_category("mcp_tool.<name>")` for AppSignal grouping.

### ai_indexer.py — Core AI Methods

| Span Name | Method | Attributes |
|---|---|---|
| `get_image_embedding` | `get_image_embedding()` | (none — high-frequency, kept lightweight) |
| `index_local_directory` | `index_local_directory()` | `index.force_reindex`, `index.media_dir`, `index.loaded_from_cache`, `index.file_count` |
| `indexer_search` | `search()` | `search.query`, `search.top_k`, `search.result_count` |

### Trace Tree Example

```
POST /api/predict (auto-instrumented by Starlette)
  └── semantic_search (app.py)
        └── indexer_search (ai_indexer.py)
              └── get_image_embedding (ai_indexer.py — text encoding step)
```

### Why Custom Spans AND Custom Metrics

Custom spans provide trace-level visibility in AppSignal's Performance dashboard — you can drill into individual requests and see time spent in each operation. However, AppSignal's Anomaly Detection triggers operate on **custom metrics** (`set_gauge`, `increment_counter`), not on span attributes. To set up automated alerts (e.g., "alert when search latency exceeds 5 seconds"), explicit `set_gauge()` calls are required alongside the spans.

## Performance Monitoring — Custom Metrics

### Gauges (set_gauge)

| Metric | Source Function | Description |
|---|---|---|
| `semantic_search.duration_ms` | `semantic_search()` | End-to-end search latency in milliseconds |
| `semantic_search.result_count` | `semantic_search()` | Number of results returned |
| `semantic_search.top_similarity` | `semantic_search()` | Highest similarity score in results |
| `semantic_search.avg_similarity` | `semantic_search()` | Average similarity score across results |
| `reindex.duration_ms` | `reindex_media()` | Full reindex duration in milliseconds |
| `reindex.file_count` | `reindex_media()` | Number of files after reindex |
| `index.total_files` | `get_index_stats()` | Current total indexed files |
| `index.images` | `get_index_stats()` | Current indexed image count |
| `index.videos` | `get_index_stats()` | Current indexed video count |

### Counters (increment_counter)

| Metric | Source Function | Description |
|---|---|---|
| `semantic_search.calls` | `semantic_search()` | Total search invocations |
| `semantic_search.zero_results` | `semantic_search()` | Searches returning no results |
| `semantic_search.errors` | `semantic_search()` | Failed search calls |
| `reindex.calls` | `reindex_media()` | Total reindex invocations |
| `reindex.errors` | `reindex_media()` | Failed reindex calls |
| `get_index_stats.calls` | `get_index_stats()` | Total stats invocations |

## Error Reporting — send_error_with_context() with Severity Tags

All error reporting uses `send_error_with_context()` as a context manager with `set_params()` to attach severity and source metadata. AppSignal's Python SDK has no native severity parameter, so severity is passed as a custom parameter that appears in the error detail view and can be used for filtering.

### Why Severity Tags

Not all errors are equal. A SigLIP model loading failure at startup (`critical`) means the entire server is non-functional. A video frame extraction failure (`warning`) means one video won't be indexed, but everything else continues. A FAISS search crash (`error`) affects the current request but doesn't bring down the server. Tagging errors with severity enables prioritized triage in AppSignal's error inbox.

### Why Validation Errors Are Reported

Validation checks (e.g., `if not os.path.exists(file_path)`) return JSON error responses without raising exceptions. Since `send_error()` originally only existed in `except` blocks, these validation failures were invisible to AppSignal — users would trigger "file not found" errors repeatedly, but nothing appeared in the error inbox. The fix: create synthetic exceptions (`FileNotFoundError`, `ValueError`) at validation points and report them as tagged warnings.

### app.py — Error Reporting Locations

| Location | What It Catches | Severity | Source Tag |
|---|---|---|---|
| Media download `except` block | HF dataset download failures | `warning` | `media_download` |
| Indexer init `except` block | Model loading or indexing failures at startup | `critical` | `indexer_init` |
| `semantic_search()` empty query validation | Empty or whitespace-only search queries | `warning` | `semantic_search` |
| `semantic_search()` `except` block | Search crashes | `error` | `semantic_search` |
| `get_media_details()` file-not-found validation | Requests for files that don't exist on disk | `warning` | `get_media_details` |
| `get_media_details()` `except` block | File access errors | `error` | `get_media_details` |
| `reindex_media()` `except` block | Reindex failures | `error` | `reindex_media` |
| `get_index_stats()` `except` block | Stats computation errors | `error` | `get_index_stats` |

### ai_indexer.py — Error Reporting Locations

| Location | What It Catches | Severity | Source Tag |
|---|---|---|---|
| `__init__()` model loading `except` block | SigLIP model download/load failures | `critical` | `model_loading` |
| `extract_video_frames()` `except` block | Video frame extraction errors | `warning` | `video_frame_extraction` |
| `get_image_embedding()` `except` block | SigLIP inference errors | `error` | `image_embedding` |
| `index_local_directory()` file processing `except` block | Per-file indexing errors | `warning` | `file_indexing` |
| `save_index()` `except` block | FAISS index save failures | `error` | `index_save` |
| `load_index()` `except` block | FAISS index load failures | `error` | `index_load` |
| `search()` `except` block | Search/embedding errors | `error` | `indexer_search` |

### Severity Classification Rationale

| Severity | Meaning | Examples |
|---|---|---|
| `critical` | Server is non-functional or cannot start | SigLIP model fails to load, indexer init fails |
| `error` | Current operation failed, server continues | FAISS search crash, index save/load failure, embedding computation error |
| `warning` | Expected failure or degraded result, server unaffected | File not found, empty query, single file indexing error, video frame extraction error, demo media download failure |

## Auto-Instrumented by AppSignal

| What | How | Data |
|---|---|---|
| HTTP request tracing | Starlette instrumentation on Gradio's FastAPI app | Per-route response times, throughput, error rates |
| Host metrics | `enable_host_metrics=True` | CPU, memory, disk usage from inside the HF Space container |

## Recommended AppSignal Monitors

| Monitor | Type | Configuration |
|---|---|---|
| Error alerts | Notification settings | App settings > Notifications > "Every occurrence" or "First after close" |
| Slow search detection | Anomaly detection trigger | Metric: `semantic_search.duration_ms`, condition: goes above 5000, warm-up: 2 min |
| Uptime monitoring | Uptime monitor | URL: `https://mugdhav-mediasearchmcp.hf.space/`, warm-up: 2 min |

## Bug Fixes During Implementation

### BaseModelOutputWithPooling (ai_indexer.py)

Newer `transformers` versions return `BaseModelOutputWithPooling` instead of a raw tensor from `get_image_features()` and `get_text_features()`. Fixed by extracting `pooler_output`:

```python
image_features = self.model.get_image_features(**inputs)
if not isinstance(image_features, torch.Tensor):
    image_features = image_features.pooler_output
```

Applied to both `get_image_embedding()` and `search()`.

### AppSignal auto-discovery failure

`__appsignal__.py` auto-discovery was unreliable on HF Spaces. Replaced with inline `Appsignal()` configuration in `app.py` with explicit `os.getenv()` reads. Also moved `load_dotenv()` before AppSignal initialization so `.env` keys work locally.

### Starlette instrumentation scope

Initial implementation used `StarletteInstrumentor().instrument()` (global monkey-patch). AppSignal docs recommend `StarletteInstrumentor().instrument_app(app)` applied to the specific app instance. Fixed by applying per-app instrumentation to `demo.app` before `demo.launch()`.

### Validation errors invisible to error tracking

Validation checks (`if not os.path.exists(...)`, `if not query.strip()`) returned JSON error responses without raising exceptions. Since `send_error()` only existed in `except` blocks, these failures never reached AppSignal. Fixed by creating synthetic exceptions and reporting them at validation points.
