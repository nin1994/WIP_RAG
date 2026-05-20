"""
llm_layer.py
------------
Runs a local Qwen2.5-7B GGUF model via llama-cpp-python.
Builds a schema-aware prompt using the Qwen2.5 chat template
(im_start / im_end tokens) and extracts a strict JSON query from the output.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

logger = logging.getLogger(__name__)

# ── Model path — override with env var MODEL_PATH if needed ──────────────────
DEFAULT_MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    str(Path.home() / "models" / "qwen2.5-7b-instruct-q4_k_m.gguf"),
)

_llm = None   # lazy-loaded singleton


def _load_model(model_path: str = DEFAULT_MODEL_PATH):
    """Lazy-load the llama-cpp-python Llama instance."""
    global _llm
    if _llm is not None:
        return _llm

    try:
        from llama_cpp import Llama  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "llama-cpp-python is not installed. "
            "Run: pip install llama-cpp-python"
        ) from exc

    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model not found at '{model_path}'. "
            "Set the MODEL_PATH environment variable to the correct path."
        )

    logger.info("Loading model from %s …", model_path)
    _llm = Llama(
        model_path=model_path,
        n_ctx=4096,
        n_threads=os.cpu_count() or 4,
        n_gpu_layers=-1,   # offload all layers to GPU if available
        verbose=False,
    )
    logger.info("Model loaded.")
    return _llm


# ── Prompt construction ───────────────────────────────────────────────────────
_SYSTEM_PROMPT = """\
You are a precise query-generation assistant for a Vehicle Routing Problem (VRP) database.
You are given a schema describing three pandas DataFrames.
Your task is to convert the user's natural-language question into a structured JSON query object.

Rules:
1. Return ONLY a single valid JSON object — no explanation, no markdown, no surrounding text.
2. The JSON must conform to this schema:
{
  "dataframe": "<df_name> (for single-table queries)",
  "join": { "left": "<df_name>", "right": "<df_name>", "on": "<column>" },
  "filter": [
    { "dataframe": "<df_name>", "column": "<col>", "operator": "<op>", "value": <val> }
  ],
  "select": ["<df_name>.<col>", ...],
  "aggregate": { "column": "<df_name>.<col>", "function": "<func>" },
  "sort": { "column": "<df_name>.<col>", "order": "asc|desc" },
  "limit": <integer>
}
3. Allowed operators : >, <, ==, !=, >=, <=, contains, isnull, notnull
4. Allowed aggregate functions: sum, mean, count, min, max
5. Omit any key you do not need — do not include null or empty values.
6. Column references in "select", "aggregate.column", and "sort.column" must be prefixed
   with the dataframe name, e.g. df_drivers.earliest_start_time
7. Dataframe names must exactly match one of: df_drivers, df_vehicles, df_vehicle_driver_restrictions
"""

_QUERY_TEMPLATE = """\
### DATABASE SCHEMA
{schema}

### USER QUESTION
{question}

### JSON QUERY (no explanation, no markdown, output JSON only):
"""


def build_prompt(question: str, schema_text: str) -> str:
    """
    Construct a Qwen2.5-style chat prompt using im_start / im_end tokens.
    """
    user_content = _QUERY_TEMPLATE.format(schema=schema_text, question=question)

    prompt = (
        "<|im_start|>system\n"
        f"{_SYSTEM_PROMPT.strip()}\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{user_content.strip()}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    return prompt


def _extract_json(raw: str) -> dict:
    """
    Find the first complete JSON object in *raw* by locating the
    outermost { … } and parsing it.  Raises ValueError on failure.
    """
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in model output:\n{raw!r}")
    candidate = raw[start : end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse JSON from model output: {exc}\n{candidate!r}") from exc


def generate_query(question: str, schema_text: str, model_path: str = DEFAULT_MODEL_PATH) -> dict:
    """
    Send *question* + *schema_text* to the local LLM and return the parsed
    JSON query dict.
    """
    llm = _load_model(model_path)
    prompt = build_prompt(question, schema_text)

    logger.info("Sending prompt to LLM …")
    response = llm(
        prompt,
        max_tokens=512,
        temperature=0.1,
        stop=["<|im_end|>", "<|im_start|>"],
        echo=False,
    )

    raw_text: str = response["choices"][0]["text"]
    logger.debug("Raw LLM output: %r", raw_text)

    return _extract_json(raw_text)


# ── Fallback: rule-based stub (used when model is not available) ──────────────
def generate_query_stub(question: str, schema_text: str) -> dict:
    """
    Very simple keyword-based fallback that produces a valid JSON query
    without a real LLM.  Used in demo / CI mode when the GGUF file is absent.
    """
    q = question.lower()

    if any(k in q for k in ("restrict", "restriction")):
        base: dict = {"dataframe": "df_vehicle_driver_restrictions"}
    elif any(k in q for k in ("vehicle", "truck", "van")):
        base = {"dataframe": "df_vehicles"}
    else:
        base = {"dataframe": "df_drivers"}

    if "available" in q:
        base["filter"] = [
            {"dataframe": "df_drivers", "column": "available", "operator": "==", "value": True}
        ]

    if any(k in q for k in ("count", "how many")):
        col = base["dataframe"] + "." + "id"
        base["aggregate"] = {"column": col, "function": "count"}

    if "limit" in q or "top" in q or "first" in q:
        base["limit"] = 5

    return base
