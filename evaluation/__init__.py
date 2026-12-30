import os

# Both libraries send usage statistics by default. Switch that off before they are ever imported.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

from evaluation import custom_metrics, deepeval_metrics, ragas_metrics  # noqa: E402,F401  (importing registers the metrics)
