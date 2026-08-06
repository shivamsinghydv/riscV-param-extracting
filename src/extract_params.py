#!/usr/bin/env python3
"""
Extract architectural parameters from RISC-V spec chunks using two LLMs
(Gemini via Google AI Studio, and an open-weight model via OpenRouter), and
log both models' output side by side for comparison against UDB ground truth.

Setup:
    pip install requests
    export GEMINI_API_KEY="..."       # https://aistudio.google.com/apikey
    export OPENROUTER_API_KEY="..."   # https://openrouter.ai/keys

Usage:
    python3 extract_params_openrouter.py \
        --chunks riscv_spec_chunks_regrouped.jsonl \
        --out extraction_results.jsonl \
        --limit 20            # optional, for a quick test run first
        --start 0              # optional, resume from a specific line

Resumable: if --out already exists, chunk_ids already present are skipped,
so you can re-run after a crash / rate-limit without redoing work.

Note on OpenRouter free models: free-tier models on OpenRouter are rate
limited per-account (not just per-model) and the specific free models
available rotate over time. Check https://openrouter.ai/models?max_price=0
for what's currently free before you run the full batch, and adjust
OPENROUTER_MODEL below if the one hardcoded here has been retired.
"""
import argparse
import hashlib
import json
import os
import socket
import ssl
import sys
import time
import urllib.request
import urllib.error

try:
    import certifi
    _SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    # certifi not installed -- fall back to system default, which is what
    # was failing before. Run: pip install certifi
    _SSL_CONTEXT = ssl.create_default_context()

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3-flash-preview")
GEMINI_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)

# Free-tier model availability on OpenRouter changes without notice.
# Run: curl -s "https://openrouter.ai/api/v1/models" | python3 -c \
#   "import json,sys; d=json.load(sys.stdin); print('\n'.join(m['id'] for m in d['data'] if m['id'].endswith(':free')))"
# and set OPENROUTER_MODEL to something from that live list before running.
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
# OpenRouter asks for these for its free-tier attribution/rankings; harmless
# to set, and some free models are gated behind having them present.
OPENROUTER_SITE_URL = "https://github.com/riscv/riscv-unified-db"
OPENROUTER_SITE_NAME = "riscv-param-extraction"

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Schema loading
# ---------------------------------------------------------------------------

def load_param_schema(path: str) -> dict:
    """param_schema.jsonl is (despite the extension) a single pretty-printed
    JSON Schema object -- the actual schema riscv-unified-db uses for a
    'parameter' entry. Load it whole and embed it in the prompt so the
    model's output matches the real target format, not a guessed one."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_system_prompt(param_schema: dict) -> str:
    schema_text = json.dumps(param_schema, indent=2)
    return f"""You are analyzing RISC-V ISA specification text to identify \
architectural parameters -- values, fields, or behaviors that an implementation \
may choose or that vary across implementations (as opposed to fixed, mandatory \
behavior that is identical on every conformant implementation).

STRONG SIGNAL WORDS: the following words/phrases, when applied to a value, \
field, or behavior, are strong indicators that it is a parameter. Treat their \
presence as a trigger to look closely, but confirm against the surrounding \
sentence -- not every occurrence marks a parameter (e.g. "should" used as \
general guidance to software, not describing implementation latitude, is not \
a parameter):
  - "may" / "might" / "should"
  - "optional" / "optionally"
  - "implementation-defined" / "implementation-specific"
Conversely, text with NONE of these signals, describing a fixed encoding, \
mandatory behavior, or structural convention that is identical on every \
conformant implementation, is NOT a parameter -- do not force an extraction \
just because a chunk was given to you. Returning an empty "parameters" list \
is the correct output for such chunks.

Each parameter you find must be output as an object conforming EXACTLY to this \
JSON Schema (this is the real schema riscv-unified-db uses for parameters):

{schema_text}

Notes on filling it in:
- "$schema" is always the literal string "param_schema.json#".
- "kind" is always the literal string "parameter".
- "name" should be the parameter's formal name if the spec gives it one \
(e.g. a named WARL field, a defined constant like MXLEN). Omit "name" entirely \
if the spec describes the parameter without giving it a formal name.
- "long_name" is a short human-readable label for the parameter.
- "description" is the parameter's description, in your own words, including \
the range/set of valid values if the spec states them.
- "definedBy" is the extension (e.g. "Zkt", "Smstateen") that must be \
implemented for this parameter to exist. Use null if the parameter applies \
unconditionally within the base ISA.
- "schema" is a JSON Schema draft-07 fragment describing the parameter's own \
valid values (e.g. {{"type": "integer", "minimum": 0}} or an enum of allowed \
values), based on what the spec text states.
- "requirements" (optional) is any additional condition beyond "definedBy".
- "$source" should be the section heading of the chunk this parameter was \
extracted from (given to you below), so extractions can be traced back to \
their source text.

In addition to the schema fields above, also include two auxiliary fields on \
every parameter object, NOT part of the official schema but needed for review:
- "source_quote": the exact sentence(s) from the chunk, verbatim, that \
establish this as a parameter. Do not invent parameters not directly \
supported by the text.
- "confidence": "high", "medium", or "low".

If the chunk contains no architectural parameters, return an empty \
"parameters" list.

Respond ONLY with valid JSON, no other text, in this envelope:
{{
  "parameters": [ /* array of parameter objects as described above */ ]
}}
"""


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

# TODO: replace these with 2-3 real examples pulled from riscv-unified-db's
# arch/*.yaml files (one named, one unnamed, one config-dependent) so both
# models anchor to the maintainers' actual definition of "parameter" rather
# than a generic one. Few-shot examples matter more here than prompt wording.
FEW_SHOT_EXAMPLES = """Example input chunk:
"The number of physical memory protection (PMP) entries, if implemented, is \
IMPLEMENTATION-DEFINED, and may be zero. Implementations may support 0, 16, or 64 entries."

Example output:
{
  "parameters": [
    {
      "$schema": "param_schema.json#",
      "kind": "parameter",
      "long_name": "Number of PMP entries",
      "description": "The number of physical memory protection (PMP) entries an implementation provides. May be zero if PMP is not implemented.",
      "definedBy": null,
      "schema": {
        "type": "integer",
        "enum": [0, 16, 64]
      },
      "$source": "Physical Memory Protection",
      "source_quote": "The number of physical memory protection (PMP) entries, if implemented, is IMPLEMENTATION-DEFINED, and may be zero. Implementations may support 0, 16, or 64 entries.",
      "confidence": "high"
    }
  ]
}
"""


def build_user_prompt(chunk: dict) -> str:
    return (
        f"{FEW_SHOT_EXAMPLES}\n\n"
        f"Now extract parameters from this chunk.\n\n"
        f"Source file: {chunk['source_file']}\n"
        f"Section: {chunk['section_heading']}\n\n"
        f"Text:\n{chunk['text']}"
    )


# ---------------------------------------------------------------------------
# API calls
# ---------------------------------------------------------------------------

def _post_json(url: str, headers: dict, payload: dict, timeout: int = 90) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout, context=_SSL_CONTEXT) as resp:
        body = resp.read().decode("utf-8")
    if not body.strip():
        raise RuntimeError("Empty response body")
    return json.loads(body)


def call_with_retry(fn, *args, max_retries=6, base_delay=5, **kwargs):
    """Retry on rate limits (429), transient server errors (5xx), timeouts,
    connection errors, and empty/malformed JSON responses (which can happen
    mid-backoff on some providers) with exponential backoff. Anything else
    (e.g. 400 bad request, 401/403 auth) raises immediately since retrying
    won't help."""
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                delay = base_delay * (2 ** attempt)
                print(f"  [retry] HTTP {e.code}, waiting {delay}s "
                      f"(attempt {attempt + 1}/{max_retries})", file=sys.stderr)
                time.sleep(delay)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, socket.timeout,
                json.JSONDecodeError, RuntimeError) as e:
            delay = base_delay * (2 ** attempt)
            print(f"  [retry] {type(e).__name__}: {e}, waiting {delay}s "
                  f"(attempt {attempt + 1}/{max_retries})", file=sys.stderr)
            time.sleep(delay)
            continue
    raise RuntimeError(f"Exceeded {max_retries} retries")


def call_gemini(prompt: str, system_prompt: str, api_key: str) -> dict:
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0,
            "response_mime_type": "application/json",
        },
    }
    raw = call_with_retry(_post_json, GEMINI_URL, headers, payload)
    text = raw["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(text)


def call_openrouter(prompt: str, system_prompt: str, api_key: str) -> dict:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "HTTP-Referer": OPENROUTER_SITE_URL,
        "X-Title": OPENROUTER_SITE_NAME,
    }
    payload = {
        "model": OPENROUTER_MODEL,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
    }
    raw = call_with_retry(_post_json, OPENROUTER_URL, headers, payload)
    if "error" in raw:
        raise RuntimeError(f"OpenRouter error: {raw['error']}")
    text = raw["choices"][0]["message"]["content"]
    return json.loads(text)


# ---------------------------------------------------------------------------
# Comparison / disagreement flagging
# ---------------------------------------------------------------------------

def normalize_names(result: dict) -> set:
    names = set()
    for p in result.get("parameters", []):
        key = (p.get("name") or p.get("source_quote", "")[:60]).strip().lower()
        names.add(key)
    return names


def flag_disagreement(gemini_result: dict, openrouter_result: dict) -> dict:
    g_names = normalize_names(gemini_result)
    o_names = normalize_names(openrouter_result)
    g_count = len(gemini_result.get("parameters", []))
    o_count = len(openrouter_result.get("parameters", []))
    return {
        "gemini_count": g_count,
        "openrouter_count": o_count,
        "count_mismatch": g_count != o_count,
        "only_in_gemini": sorted(g_names - o_names),
        "only_in_openrouter": sorted(o_names - g_names),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def chunk_id(chunk: dict) -> str:
    key = f"{chunk['source_file']}::{chunk['section_heading']}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def load_done_ids(out_path: str) -> set:
    """A chunk only counts as done if BOTH models actually succeeded.
    Chunks where either model errored are left out of the returned set so
    they get retried on the next run, instead of being permanently stuck
    with a failed result just because a record with that chunk_id exists."""
    done = set()
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    cid = rec["chunk_id"]
                    gemini_ok = "error" not in rec.get("gemini_result", {})
                    openrouter_ok = "error" not in rec.get("openrouter_result", {})
                    if gemini_ok and openrouter_ok:
                        done.add(cid)
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--schema", default="param_schema.jsonl",
                     help="path to the param_schema.jsonl JSON Schema file")
    ap.add_argument("--out", default="extraction_results.jsonl")
    ap.add_argument("--limit", type=int, default=None,
                     help="only process the first N un-done chunks (for test runs)")
    ap.add_argument("--start", type=int, default=0,
                     help="skip the first N lines of the chunks file")
    ap.add_argument("--sleep", type=float, default=1.0,
                     help="seconds to sleep between chunks, to stay under free-tier RPM limits")
    args = ap.parse_args()

    gemini_key = os.environ.get("GEMINI_API_KEY")
    openrouter_key = os.environ.get("OPENROUTER_API_KEY")
    if not gemini_key or not openrouter_key:
        sys.exit("Set GEMINI_API_KEY and OPENROUTER_API_KEY environment variables first.")

    param_schema = load_param_schema(args.schema)
    system_prompt = build_system_prompt(param_schema)

    with open(args.chunks, "r", encoding="utf-8") as f:
        all_chunks = [json.loads(line) for line in f if line.strip()]
    all_chunks = all_chunks[args.start:]

    done_ids = load_done_ids(args.out)
    print(f"Loaded {len(all_chunks)} chunks, {len(done_ids)} already done.")

    processed = 0
    with open(args.out, "a", encoding="utf-8") as out_f:
        for chunk in all_chunks:
            cid = chunk_id(chunk)
            if cid in done_ids:
                continue
            if args.limit is not None and processed >= args.limit:
                break

            prompt = build_user_prompt(chunk)
            print(f"[{processed+1}] {chunk['source_file']} :: {chunk['section_heading'][:60]}")

            try:
                gemini_result = call_gemini(prompt, system_prompt, gemini_key)
            except Exception as e:
                print(f"  Gemini FAILED: {e}", file=sys.stderr)
                gemini_result = {"error": str(e), "parameters": []}

            try:
                openrouter_result = call_openrouter(prompt, system_prompt, openrouter_key)
            except Exception as e:
                print(f"  OpenRouter FAILED: {e}", file=sys.stderr)
                openrouter_result = {"error": str(e), "parameters": []}

            record = {
                "chunk_id": cid,
                "source_file": chunk["source_file"],
                "section_heading": chunk["section_heading"],
                "gemini_result": gemini_result,
                "openrouter_result": openrouter_result,
                "disagreement": flag_disagreement(gemini_result, openrouter_result),
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()

            processed += 1
            time.sleep(args.sleep)

    print(f"Done. Processed {processed} new chunks this run. Output: {args.out}")


if __name__ == "__main__":
    main()
