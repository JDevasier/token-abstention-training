"""XGrammar schema constraints for autoregressive JSON-Complete generation."""

from __future__ import annotations

import json
from importlib.metadata import version


def constraint_backend_label() -> str:
    return f"xgrammar=={version('xgrammar')}"


def frame_schema(keys) -> dict:
    keys = sorted(keys)
    return {
        "type": "object",
        "properties": {key: {"type": "string"} for key in keys},
        "required": keys,
        "additionalProperties": False,
    }


def build_fenced_ebnf(keys) -> str:
    """Wrap XGrammar's strict JSON-schema EBNF inside ```json\\n...\\n``` fences."""
    import xgrammar as xgr

    schema_json = json.dumps(frame_schema(keys), ensure_ascii=False)
    ebnf = str(xgr.Grammar.from_json_schema(schema_json, strict_mode=True))
    if "root ::=" not in ebnf:
        raise ValueError("Unexpected XGrammar EBNF without root production")
    return (
        ebnf.replace("root ::=", "json_root ::=", 1)
        + '\nroot ::= "```json\\n" json_root "\\n```"\n'
    )


class SchemaConstraintCompiler:
    """Compiles and caches per-schema XGrammar matchers for a HuggingFace tokenizer."""

    def __init__(self, tokenizer, vocab_size: int | None = None, max_threads: int = 8):
        import xgrammar as xgr

        full_vocab = vocab_size if vocab_size is not None else len(tokenizer)
        self.tokenizer_info = xgr.TokenizerInfo.from_huggingface(
            tokenizer, vocab_size=full_vocab,
        )
        self.compiler = xgr.GrammarCompiler(self.tokenizer_info, max_threads=max_threads)
        self._cache: dict[tuple[str, ...], object] = {}

    def compile_keys(self, keys):
        key_tuple = tuple(sorted(keys))
        compiled = self._cache.get(key_tuple)
        if compiled is None:
            compiled = self.compiler.compile_grammar(build_fenced_ebnf(key_tuple))
            self._cache[key_tuple] = compiled
        return compiled

    def build_logits_processor(self, inventories):
        import xgrammar.contrib.hf as xhf

        compiled_list = [self.compile_keys(keys) for keys in inventories]
        return xhf.LogitsProcessor(compiled_list)


def build_schema_compiler(tokenizer, vocab_size: int | None = None, max_threads: int = 8):
    return SchemaConstraintCompiler(tokenizer, vocab_size=vocab_size, max_threads=max_threads)
