"""Tiny word-level vocabulary for the synthetic pick-and-place task.

This is deliberately *not* a general tokenizer.  It keeps the reference model
small enough to read end to end.  For real robot data swap it for the language
tokenizer/decoder of your VLM backbone (e.g. Gemma used by pi0 / pi0.5).
"""

from __future__ import annotations

from typing import Iterable, Sequence

SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")
COLOR_NAMES = ("red", "blue", "green", "yellow")
# Each verb is paired with a preposition that keeps the toy sentence grammatical.
VERB_PREP = (("put", "on"), ("place", "on"), ("move", "to"), ("carry", "to"))


def instruction_for(obj_color: str, goal_color: str, verb: str, prep: str) -> str:
    return f"{verb} the {obj_color} block {prep} the {goal_color} pad"


def all_instruction_words() -> set[str]:
    words: set[str] = set()
    for obj in COLOR_NAMES:
        for goal in COLOR_NAMES:
            for verb, prep in VERB_PREP:
                words.update(instruction_for(obj, goal, verb, prep).split())
    return words


class Vocab:
    """Bidirectional word <-> id mapping with four reserved special tokens."""

    def __init__(self, tokens: Sequence[str]) -> None:
        self.itos = list(tokens)
        if len(set(self.itos)) != len(self.itos):
            raise ValueError("vocab contains duplicate tokens")
        self.stoi = {token: index for index, token in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    @property
    def pad_id(self) -> int:
        return self.stoi["<pad>"]

    @property
    def bos_id(self) -> int:
        return self.stoi["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.stoi["<eos>"]

    @property
    def unk_id(self) -> int:
        return self.stoi["<unk>"]

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [self.stoi.get(word, self.unk_id) for word in text.lower().split()]
        if add_bos:
            ids = [self.bos_id, *ids]
        if add_eos:
            ids = [*ids, self.eos_id]
        return ids

    def decode(self, ids: Iterable[int], *, stop_at_eos: bool = True) -> str:
        words: list[str] = []
        specials = set(SPECIAL_TOKENS)
        for token_id in ids:
            token_id = int(token_id)
            token = self.itos[token_id]
            if token == "<eos>" and stop_at_eos:
                break
            if token not in specials:
                words.append(token)
        return " ".join(words)


def toy_vocab() -> Vocab:
    """Deterministic vocabulary containing all words of the toy task."""
    return Vocab(SPECIAL_TOKENS + tuple(sorted(all_instruction_words())))
