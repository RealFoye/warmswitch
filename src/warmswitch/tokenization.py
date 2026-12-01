"""Tokenizers used by the local backend.

Real models use their Hugging Face tokenizer (:class:`HFTokenizer`).  The
offline demo uses two deliberately different tokenizers so that the prefix
alignment logic is exercised across vocabularies, the way it would be across
model families.
"""

from __future__ import annotations

from typing import Iterable, Protocol


class Tokenizer(Protocol):
    vocab_size: int

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: Iterable[int]) -> str: ...


class ByteTokenizer:
    """One token per UTF-8 byte. Vocabulary of 256."""

    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: Iterable[int]) -> str:
        return bytes(i for i in ids if 0 <= i < 256).decode("utf-8", errors="replace")


class BPETokenizer:
    """A byte-level BPE trained on the fly with the ``tokenizers`` library.

    Training is deterministic for a given corpus and vocabulary size, so two
    runs of the demo produce the same token ids.
    """

    def __init__(self, corpus: Iterable[str], vocab_size: int = 2048):
        from tokenizers import Tokenizer as _Tok
        from tokenizers import decoders, models, pre_tokenizers, trainers

        tok = _Tok(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            show_progress=False,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train_from_iterator(list(corpus), trainer=trainer)
        self._tok = tok
        self.vocab_size = tok.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text).ids

    def decode(self, ids: Iterable[int]) -> str:
        return self._tok.decode(list(ids))


class HFTokenizer:
    """Wraps a ``transformers`` tokenizer. Its own chat template can be used
    through :class:`warmswitch.templates.HFChatTemplate`."""

    def __init__(self, tokenizer):
        self.hf = tokenizer
        self.vocab_size = len(tokenizer)

    def encode(self, text: str) -> list[int]:
        return self.hf.encode(text, add_special_tokens=False)

    def decode(self, ids: Iterable[int]) -> str:
        return self.hf.decode(list(ids), skip_special_tokens=False)
