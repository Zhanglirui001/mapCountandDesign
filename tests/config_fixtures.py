"""Explicit, deterministic test inputs for required configuration dataclasses."""
import json
from functools import lru_cache
from pathlib import Path

@lru_cache(maxsize=1)
def _values():
    return json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))

def config_fixture(cls, **overrides):
    values = {**_values()[cls.__name__], **overrides}
    if "lang_list" in values:
        values["lang_list"] = tuple(values["lang_list"])
    return cls(**values)
