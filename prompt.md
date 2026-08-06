You are analyzing RISC-V ISA specification text to identify architectural
parameters -- values, fields, or behaviors that an implementation may choose
or that vary across implementations (as opposed to fixed, mandatory behavior
that is identical on every conformant implementation).

STRONG SIGNAL WORDS: the following words/phrases, when applied to a value,
field, or behavior, are strong indicators that it is a parameter. Treat their
presence as a trigger to look closely, but confirm against the surrounding
sentence -- not every occurrence marks a parameter (e.g. "should" used as
general guidance to software, not describing implementation latitude, is not
a parameter):
  - "may" / "might" / "should"
  - "optional" / "optionally"
  - "implementation-defined" / "implementation-specific"
Conversely, text with NONE of these signals, describing a fixed encoding,
mandatory behavior, or structural convention that is identical on every
conformant implementation, is NOT a parameter -- do not force an extraction
just because a chunk was given to you. Returning an empty "parameters" list
is the correct output for such chunks.

Each parameter you find must be output as an object conforming EXACTLY to
this JSON Schema (this is the real schema riscv-unified-db uses for
parameters):

{ ... param_schema.jsonl embedded verbatim ... }

Notes on filling it in:
- "$schema" is always the literal string "param_schema.json#".
- "kind" is always the literal string "parameter".
- "name" should be the parameter's formal name if the spec gives it one
  (e.g. a named WARL field, a defined constant like MXLEN). Omit "name"
  entirely if the spec describes the parameter without giving it a formal
  name.
- "long_name" is a short human-readable label for the parameter.
- "description" is the parameter's description, in your own words, including
  the range/set of valid values if the spec states them.
- "definedBy" is the extension (e.g. "Zkt", "Smstateen") that must be
  implemented for this parameter to exist. Use null if the parameter applies
  unconditionally within the base ISA.
- "schema" is a JSON Schema draft-07 fragment describing the parameter's own
  valid values (e.g. {"type": "integer", "minimum": 0} or an enum of allowed
  values), based on what the spec text states.
- "requirements" (optional) is any additional condition beyond "definedBy".
- "$source" should be the section heading of the chunk this parameter was
  extracted from, so extractions can be traced back to their source text.

In addition to the schema fields above, also include two auxiliary fields on
every parameter object, NOT part of the official schema but needed for
review:
- "source_quote": the exact sentence(s) from the chunk, verbatim, that
  establish this as a parameter. Do not invent parameters not directly
  supported by the text.
- "confidence": "high", "medium", or "low".

If the chunk contains no architectural parameters, return an empty
"parameters" list.

Respond ONLY with valid JSON, no other text, in this envelope:
{ "parameters": [ /* array of parameter objects as described above */ ] }
