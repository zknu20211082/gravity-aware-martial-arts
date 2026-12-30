"""Constrained greedy decoding with a finite-state machine over the vocabulary.

For a clip with detected codes C the permitted output is

    text := line* closing
    line := header sentence newline        with one header per code in C, each used at most once

The model chooses the order of the codes and when to stop. The header, which holds the code, the
measured value and the limit, is copied token by token. The sentence may contain only numbers that
occur in the header of its line.
"""

import copy
import re
import unicodedata

import torch
from transformers import LogitsProcessor

MIN_SENTENCE, MAX_SENTENCE = 6, 80  # tokens
NUMBER = r"\d+(?:\.\d+)?"
SENTENCE_END = (".", "。", "!", "！")


class Vocabulary:
    """Token classes: permitted in a sentence, single digits, decimal points, sentence ends."""

    def __init__(self, tokenizer, size, device):
        blocked = torch.zeros(size, dtype=torch.bool)
        chinese = torch.zeros(size, dtype=torch.bool)
        self.digit, self.dot, self.stop, self.newline = {}, set(), set(), None
        special = set(tokenizer.all_special_ids)
        for i in range(size):
            s = tokenizer.decode([i])
            if len(s) == 1 and s in "0123456789":
                self.digit[i] = s
            if s == ".":
                self.dot.add(i)
            if s.rstrip().endswith(SENTENCE_END):
                self.stop.add(i)
            if s == "\n" and self.newline is None:
                self.newline = i
            separator = any(c in "|\ufffd\r\n" or unicodedata.category(c)[0] == "N" for c in s)
            blocked[i] = s == "" or i in special or separator
            chinese[i] = any("\u2e80" <= c <= "\uffef" or c == "\ufffd" for c in s)
        self.free = (~blocked).to(device)
        self.chinese = chinese.to(device)

    def without_chinese(self):
        other = copy.copy(self)
        other.free = self.free & ~self.chinese
        return other


class LineMachine:
    """Decoder state of one sequence.

    States: "choice" (selecting a code or the closing phrase), "sentence", "closing" and "done".
    While forced is not empty, its first token is the only permitted one.
    """

    def __init__(self, tokenizer, headers, closing, max_sentence=MAX_SENTENCE):
        def encode(s):
            return tokenizer.encode(s, add_special_tokens=False)

        self.headers = {code: encode(header) for code, header in headers.items()}
        self.numbers = {
            code: set(re.findall(NUMBER, header[len(code) :])) for code, header in headers.items()
        }
        self.closing = encode(closing)
        self.max_sentence = max_sentence
        self.remaining = list(headers)
        self.state = "choice"
        self.prefix = []  # tokens emitted since the last line break
        self.forced = []
        self.code = None
        self.length = 0  # tokens in the current sentence
        self.number = ""  # number being written; "#" if a further digit is not allowed

    def options(self):
        return {**{c: self.headers[c] for c in self.remaining}, None: self.closing}

    def permitted(self):
        """Set of permitted tokens, or None inside a sentence."""
        if self.forced:
            return {self.forced[0]}
        if self.state == "choice":
            k = len(self.prefix)
            return {v[k] for v in self.options().values() if v[:k] == self.prefix and len(v) > k}
        return None

    def next_characters(self):
        """Characters that continue a permitted number, and whether the number may end here."""
        allowed = self.numbers[self.code]
        n = len(self.number)
        following = {v[n] for v in allowed if v.startswith(self.number) and len(v) > n}
        complete = (
            self.number in allowed
            or self.number in ("", "#")
            or (self.number[-1] == "." and self.number[:-1] in allowed)
        )
        return following, complete

    def at_limit(self):
        return self.length >= self.max_sentence

    def advance(self, token, vocabulary):
        if self.state == "done":
            return
        if self.forced:
            self.forced.pop(0)
            if not self.forced and self.state == "closing":
                self.state = "done"
        elif self.state == "choice":
            self._choose(token)
        else:
            self._write(token, vocabulary)

    def _choose(self, token):
        self.prefix.append(token)
        k = len(self.prefix)
        matches = [(c, v) for c, v in self.options().items() if v[:k] == self.prefix]
        if len(matches) != 1:
            return
        code, tokens = matches[0]
        self.forced, self.prefix = tokens[k:], []
        if code is None:
            self.state = "closing" if self.forced else "done"
        else:
            self.remaining.remove(code)
            self.state, self.code, self.length, self.number = "sentence", code, 0, ""

    def _write(self, token, vocabulary):
        self.length += 1
        if token in vocabulary.digit:
            self.number += vocabulary.digit[token]
        elif token in vocabulary.dot and self.number and self.number[-1] not in ".#":
            decimal = self.number + "."
            known = any(v.startswith(decimal) for v in self.numbers[self.code])
            self.number = decimal if known else "#"
        else:
            self.number = ""
        if token == vocabulary.newline:
            self.state = "choice"
        elif token in vocabulary.stop and self.length >= MIN_SENTENCE:
            if not re.search(r"\d\.$", self.number):
                self.length = self.max_sentence


class ConstrainedDecoding(LogitsProcessor):
    """Sets the score of every token that the state machines do not permit to minus infinity."""

    def __init__(self, machines, vocabulary, eos, prompt_length):
        self.machines, self.vocabulary = machines, vocabulary
        self.eos, self.prompt_length = eos, prompt_length

    def __call__(self, input_ids, scores):
        out = torch.full_like(scores, float("-inf"))
        for b, machine in enumerate(self.machines):
            if input_ids.shape[1] > self.prompt_length:
                machine.advance(int(input_ids[b, -1]), self.vocabulary)
            if machine.state == "done":
                out[b, self.eos] = 0
                continue
            permitted = machine.permitted()
            if permitted is None:
                self._sentence(machine, scores[b], out[b])
            else:
                i = torch.tensor(sorted(permitted), device=scores.device)
                out[b, i] = scores[b, i]
        return out

    def _sentence(self, machine, score, out):
        vocabulary = self.vocabulary
        following, complete = machine.next_characters()
        room = machine.length < machine.max_sentence - 8
        for i, digit in vocabulary.digit.items():
            if digit in following and (room or not complete):
                out[i] = score[i]
        if "." in following:
            for i in vocabulary.dot:
                out[i] = score[i]
        if not complete:
            return
        newline = vocabulary.newline
        if machine.at_limit():
            out[:] = float("-inf")
            out[newline] = 0
            return
        out[vocabulary.free] = score[vocabulary.free]
        if machine.length >= MIN_SENTENCE:
            out[newline] = torch.maximum(score[newline], score[self.eos])
