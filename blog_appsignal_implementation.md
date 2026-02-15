## Adding Performance Monitoring to My Local Media Search MCP Server with AppSignal

The next step after building an app or MCP server is to ascertain it can actually scale up with reasonable operation performance when there are many demands. Therefore measuring response times, tracking errors, and understanding where bottlenecks occur is necessary. Which is why I decided to implement AppSignal APM in my Local Media Search MCP server (https://mugdhav-mediasearchmcp.hf.space).

### Why Monitoring Matters for an MCP Server

My MCP server uses SigLIP — a local AI vision model — to index and search photos and videos using natural language. Every search query involves encoding text into a vector with SigLIP, querying a FAISS index, and returning ranked results. Every indexing operation means loading images, extracting video frames, and computing embeddings for each file. These are CPU-intensive operations, especially on the free-tier Hugging Face Space where the server is deployed.

While the container logs of the Hugging Face Space (the host of the MCP server) provide detailed logs of events, additional performance monitoring with AppSignal enables structured metrics, historical trends, and alerting that plain logs don't offer.

### What I Instrumented

The implementation involved three layers of observability.

**Traceability tracking with OpenTelemetry spans.** I added custom spans to every MCP tool function (`semantic_search`, `get_media_details`, `reindex_media`, `get_index_stats`) and to the core AI methods in the indexer (`search`, `get_image_embedding`, `index_local_directory`). These create nested trace trees — when a user performs a search, I can trace the request through the full call chain and see exactly where time was spent: was it the SigLIP text encoding, the FAISS vector search, or something else?

**Performance monitoring with custom metrics.** I added gauges and counters that AppSignal can track over time and trigger alerts on:

- `semantic_search.duration_ms` — end-to-end search latency
- `semantic_search.top_similarity` and `semantic_search.avg_similarity` — result quality scores
- `semantic_search.zero_results` — how often searches return nothing
- `reindex.duration_ms` — how long indexing takes
- `index.total_files` — current index size

These custom metrics exist because AppSignal's built-in Anomaly Detection triggers operate on metrics, not on OpenTelemetry span attributes. Custom spans give you trace visibility in the Performance dashboard, but to set up automated alerts (e.g., "alert me when search latency exceeds 5 seconds"), you need `set_gauge()` and `increment_counter()` values that AppSignal can evaluate against thresholds.

On top of this, AppSignal's Starlette instrumentation automatically captures HTTP request tracing for every Gradio route — the web UI, the API endpoints, and the MCP SSE endpoint — with response times, throughput, and error rates out of the box.

**Error reporting with severity classification.** Every error path across the application now reports to AppSignal via `send_error_with_context()` with severity tags. This goes beyond basic exception reporting in two ways:

First, errors are tagged with severity levels — `critical`, `error`, or `warning` — using `set_params()` inside the error context. This enables filtering and prioritization in AppSignal's error inbox. A SigLIP model loading failure at startup is tagged `critical` because it means the entire server is non-functional. A video frame extraction failure is tagged `warning` because the server continues to operate — that single video just won't be indexed. A FAISS search crash is tagged `error` because it affects the current user's request but doesn't bring down the server.

Second, validation failures that aren't exceptions — like a user querying with an empty string or requesting details for a file that doesn't exist — are also reported to AppSignal. These code paths originally returned JSON error responses but never raised exceptions, so they were invisible to error tracking. Now they create synthetic `ValueError` or `FileNotFoundError` instances and report them as warnings, making them visible in the error inbox alongside real exceptions.

### What I Learned Along the Way

The integration wasn't entirely smooth. A few things I ran into:

**Transformers version compatibility.** On Hugging Face Spaces, the installed version of the `transformers` library returns a `BaseModelOutputWithPooling` object from `get_image_features()` instead of a raw tensor. This broke the embedding normalization step. The fix was straightforward — check the return type and extract `pooler_output` when needed — but it was AppSignal's error tracking that would catch issues like this in production going forward.

**AppSignal configuration auto-discovery.** Initially I used the standard `__appsignal__.py` config file with `appsignal.start()` relying on auto-discovery. AppSignal started but wasn't sending data. The issue: the `active` option defaults to `false`, and if auto-discovery of the config file fails silently, nothing gets reported. The fix was to configure the `Appsignal` instance inline in the application code with explicit environment variable reads, removing the dependency on auto-discovery entirely.

**Initialization order.** `load_dotenv()` needs to run before `Appsignal()` is initialized, otherwise environment variables from `.env` aren't available for local development. A small detail, but the kind of thing that silently breaks your setup.

**Starlette instrumentation scope.** The initial implementation used `StarletteInstrumentor().instrument()` — a global monkey-patch. AppSignal's documentation recommends `StarletteInstrumentor().instrument_app(app)` applied to the specific app instance. Since Gradio 6 builds its internal FastAPI/Starlette app during `gr.Blocks()` construction, the per-app instrumentation is applied to `demo.app` just before `demo.launch()`, matching the documented approach.

**Custom spans vs. custom metrics.** I initially assumed OpenTelemetry custom spans would be enough for alerting — that I could set anomaly detection triggers on span attributes like `search.query` or `search.result_count`. In practice, AppSignal's Anomaly Detection triggers operate on custom metrics (`set_gauge`, `increment_counter`), not on span attributes. Spans are visible in the Performance dashboard for trace-level debugging, but automated alerts require explicit metric emission. This led to adding `set_gauge()` calls for latency, similarity scores, and file counts alongside the existing spans.

**Validation errors are invisible to exception-based tracking.** After deploying, I noticed that "file not found" errors from `get_media_details()` never appeared in AppSignal's error inbox, even though users were clearly triggering them. The reason: these code paths used `if not os.path.exists(file_path): return json.dumps({"error": ...})` — a validation check that returns an error response without raising an exception. Since `send_error()` only existed in `except` blocks, these validation failures were invisible. The fix was to explicitly create and report synthetic exceptions (`FileNotFoundError`, `ValueError`) at these validation points.

**AppSignal has no native severity field.** When I wanted to classify errors by severity, I discovered that AppSignal's Python SDK doesn't have a built-in severity parameter on `send_error()`. The workaround is to use `send_error_with_context()` as a context manager, and call `set_params({"severity": "critical"})` inside it. This attaches the severity as a custom parameter that's visible in the error detail view and can be used for filtering, even though it's not a first-class field.

### What I Can Now Monitor

With this setup, I can now:

- **Detect slow searches** by setting anomaly detection triggers on `semantic_search.duration_ms`
- **Track search quality trends** through similarity score gauges over time
- **Get alerted on errors** when model inference fails or files become inaccessible, with severity classification to prioritize critical failures over warnings
- **See validation failures** that would otherwise be invisible — empty queries, missing files — because they're now reported as tagged warnings
- **Monitor host resources** — CPU and memory usage on the free-tier Space, which matters when SigLIP holds ~150MB in memory
- **Set up uptime monitoring** to detect when the Space goes to sleep or crashes
- **Trace individual requests** through the full call chain to pinpoint exactly which operation is the bottleneck

All of this runs alongside the existing Hugging Face container logs, which continue to provide the detailed event-by-event text output that's useful for debugging specific issues.

### The Setup

The full implementation touched three files plus HF Space configuration:

- **`requirements.txt`** — added `appsignal` and `opentelemetry-instrumentation-starlette`
- **`app.py`** — inline AppSignal configuration, Starlette instrumentation on `demo.app`, custom spans and metrics on all four MCP tool functions, error reporting with severity tags on all exception handlers and validation checks
- **`ai_indexer.py`** — custom spans on search, indexing, and embedding methods, error reporting with severity tags in all exception handlers
- **HF Space secrets** — `APPSIGNAL_PUSH_API_KEY` and `APPSIGNAL_APP_ENV` set via the Space settings

The MCP server is live at https://mugdhav-mediasearchmcp.hf.space — and now I can actually see what's happening under the hood.
