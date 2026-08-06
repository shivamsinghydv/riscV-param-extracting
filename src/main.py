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
import sys
import time
import urllib.request
import urllib.error

GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)

# Pick any currently-free model from https://openrouter.ai/models?max_price=0
# A couple of reasonable, capable-at-JSON options as of writing:
#   "meta-llama/llama-3.3-70b-instruct:free"
#   "qwen/qwen-2.5-72b-instruct:free"
#   "deepseek/deepseek-chat:free"
OPENROUTER_MODEL = "meta-llama/llama-3.3-70b-instruct:free"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
# OpenRouter asks for these for its free-tier attribution/rankings; harmless
# to set, and some free models are gated behind having them present.
OPENROUTER_SITE_URL = "https://github.com/riscv/riscv-unified-db"
OPENROUTER_SITE_NAME = "riscv-param-extraction"

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are analyzing RISC-V ISA specification text to identify \
architectural parameters -- values, fields, or behaviors that an implementation \
may choose or that vary across implementations (as opposed to fixed, mandatory \
behavior that is identical on every conformant implementation).

Classify each parameter you find into exactly one of:
- "named": the spec gives it an explicit name (e.g. a CSR field, a WARL field \
with a defined name, a named constant like MXLEN).
- "unnamed": the spec describes implementation-defined behavior or a range/field \
without giving it a formal name (e.g. "the number of PMP entries is \
implementation-defined" with no named constant).
- "config-dependent": behavior that depends on which extensions/config options \
are present, but is not itself a value or field (e.g. "if the Zicsr extension \
is implemented, this CSR exists").

For every parameter, you MUST include the exact sentence(s) from the source text \
that establish it as a parameter, verbatim, in "source_quote". Do not invent \
parameters not directly supported by the text. If the chunk contains no \
architectural parameters, return an empty "parameters" list.

Respond ONLY with valid JSON matching this schema, no other text:
{
  "parameters": [
    {
      "name": "string or null if unnamed",
      "type": "named | unnamed | config-dependent",
      "description": "1-2 sentence summary in your own words",
      "source_quote": "verbatim sentence(s) from the chunk",
      "related_extension_or_csr": "e.g. Zkt, mstatus, misa, or null if unclear",
      "confidence": "high | medium | low"
    }
  ]
}
"""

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
      "name": null,
      "type": "unnamed",
      "description": "The count of PMP entries an implementation provides is not fixed by the spec.",
      "source_quote": "The number of physical memory protection (PMP) entries, if implemented, is IMPLEMENTATION-DEFINED, and may be zero.",
      "related_extension_or_csr": "PMP",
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

def _post_json(url: str, headers: dict, payload: dict, timeout: int = 60) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def call_with_retry(fn, *args, max_retries=5, base_delay=5, **kwargs):
    """Retry on rate limits (429) and transient server errors (5xx) with
    exponential backoff. Anything else raises immediately."""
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
    raise RuntimeError(f"Exceeded {max_retries} retries")


def call_gemini(prompt: str, api_key: str) -> dict:
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0,
            "response_mime_type": "application/json",
        },
    }
    raw = call_with_retry(_post_json, GEMINI_URL, headers, payload)
    text = raw["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(text)


def call_openrouter(prompt: str, api_key: str) -> dict:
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
            {"role": "system", "content": SYSTEM_PROMPT},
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
    done = set()
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(json.loads(line)["chunk_id"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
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
                gemini_result = call_gemini(prompt, gemini_key)
            except Exception as e:
                print(f"  Gemini FAILED: {e}", file=sys.stderr)
                gemini_result = {"error": str(e), "parameters": []}

            try:
                openrouter_result = call_openrouter(prompt, openrouter_key)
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
