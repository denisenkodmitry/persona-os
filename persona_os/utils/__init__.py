"""Small shared helpers. Keep this module minimal — domain logic belongs in domain modules."""
from persona_os.utils.signals import infer_signals
from persona_os.utils.text import normalize_whitespace, sentence_count, word_count

__all__ = [
    "infer_signals",
    "normalize_whitespace",
    "sentence_count",
    "word_count",
]
