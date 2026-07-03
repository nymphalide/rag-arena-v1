"""`--set KEY=VALUE` flag preprocessing.

The CLI exposes runtime overrides for QuOTE slots and clustering
profiles via repeated `--set` (or `--set-clustering`) flags:

    --set llm.temperature=0.7 --set question_count=5

This module turns the list of `KEY=VALUE` strings argv hands typer
into the nested override dict shape `resolution.resolve_quote_config`
consumes:

    {"llm": {"temperature": 0.7}, "question_count": 5}

Adapter-side preprocessing, not resolution. The semantic displacement
(presets + overrides -> resolved `QuOTEConfig`) happens in
`resolution/`; this just shapes the input.
"""
from typing import Any, Dict, List


def _coerce_scalar(raw: str) -> Any:
    """Best-effort scalar coercion for a `--set` value token.

    `--set` values arrive as strings. A QuOTE slot may be an int
    (`question_count`), a float (`llm.temperature`), a bool, or a
    string (`llm.model`, `prompt`). Coerce the obvious numerics and
    booleans; leave everything else a string. Final say belongs to
    `QuOTEConfig` validation in `resolution/` -- this is convenience,
    not the type boundary.
    """
    low = raw.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def parse_set_overrides(pairs: List[str]) -> Dict[str, Any]:
    """Turn repeated `--set dotted.key=value` flags into a nested dict.

    `--set llm.temperature=0.9 --set question_count=5` becomes
    `{"llm": {"temperature": 0.9}, "question_count": 5}` -- the
    nested override shape `resolution.resolve_quote_config` displaces
    with.

    The dotted path lets the user reach any QuOTE slot, including
    nested ones (`llm.model`, `llm.temperature`) -- this is the
    runtime control surface: any model, temperature, prompt, or count
    from the command line, no code edit. Unknown or mistyped slots
    are caught downstream by `QuOTEConfig` validation, loudly.

    Raises:
        ValueError: a token is not `key=value`, or a key is empty.
    """
    overrides: Dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(
                f"--set expects KEY=VALUE, got '{pair}'. "
                f"Example: --set llm.temperature=0.7"
            )
        key, _, value = pair.partition("=")
        key = key.strip()
        if not key:
            raise ValueError(f"--set has an empty key: '{pair}'")

        segments = key.split(".")
        cursor = overrides
        for segment in segments[:-1]:
            existing = cursor.get(segment)
            if not isinstance(existing, dict):
                existing = {}
                cursor[segment] = existing
            cursor = existing
        cursor[segments[-1]] = _coerce_scalar(value)
    return overrides