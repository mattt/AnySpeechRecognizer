# SPDX-License-Identifier: Apache-2.0
"""A NumPy reference of TinyASR's decoder, joiner, and greedy search, after `src/model.rs` (Apache 2.0)."""

from __future__ import annotations

import numpy as np

MAXIMUM_SYMBOLS = 3
MAXIMUM_ZERO_DURATIONS = 5


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


class Transducer:
    """`tensors` are float32 arrays under the pack's names, and `configuration` is `tinyasr_config.json`."""

    def __init__(self, tensors: dict[str, np.ndarray], configuration: dict, language: int):
        self.t, self.c, self.language = tensors, configuration, language
        self.context, self.second = configuration["context"], configuration["secondConvolution"]
        self.allowed = self.allowed_tokens()

    def allowed_tokens(self) -> np.ndarray:
        shared, size = self.c["sharedTokens"], self.c["languageTokens"]
        first = shared + size if self.c["sharesFirstBlock"] or self.language == 0 else shared
        allowed = list(range(first))
        if self.language:
            allowed += range(shared + self.language * size, shared + (self.language + 1) * size)
        own = set(self.c["languages"][self.language]["own"])
        foreign = {character for language in self.c["languages"] for character in language["own"]} - own
        return np.array([token for token in allowed if not foreign & set(self.c["tokens"][token])])

    def initial(self):
        state = {"history": [0] * self.context}
        if "decoder.lstm.weight_hh_l0" in self.t:
            size = self.t["decoder.lstm.weight_hh_l0"].shape[1]
            state |= {"h": np.zeros(size, np.float32), "c": np.zeros(size, np.float32)}
        return self.read(state, 0)

    def read(self, state, token: int):
        state = dict(state, history=[*state["history"][1:], token])
        if "h" in state:
            x = self.t["decoder.embedding.weight"][token]
            gates = self.t["decoder.lstm.weight_ih_l0"] @ x + self.t["decoder.lstm.bias_ih_l0"]
            gates = gates + self.t["decoder.lstm.weight_hh_l0"] @ state["h"] + self.t["decoder.lstm.bias_hh_l0"]
            i, f, g, o = np.split(gates, 4)
            state["c"] = _sigmoid(f) * state["c"] + _sigmoid(i) * np.tanh(g)
            state["h"] = _sigmoid(o) * np.tanh(state["c"])
        return state

    def decode(self, state) -> np.ndarray:
        rows = self.t["decoder.embedding.weight"][state["history"]]  # [context, size]
        weight = self.t["decoder.conv.weight"]  # [size, 4, taps]
        size, _, taps = weight.shape
        groups = rows.reshape(len(rows), size // 4, 4)
        first = []
        for start in range(len(rows) - taps + 1):
            inputs = np.repeat(groups[start : start + taps], 4, axis=1)  # [taps, size, 4]
            first.append(np.maximum(np.einsum("oik,koi->o", weight, inputs), 0))
        y = first[-1]
        if self.second:
            mixed = np.einsum("ok,ko->o", self.t["decoder.conv2_dw.weight"][:, 0], np.stack(first))
            mixed = mixed + self.t["decoder.conv2_dw.bias"]
            v, g = np.split(self.t["decoder.conv2_in.weight"] @ mixed + self.t["decoder.conv2_in.bias"], 2)
            y = y + self.t["decoder.conv2_gate.g"] * (self.t["decoder.conv2_out.weight"] @ (v * g * _sigmoid(g)))
        if "h" in state:
            y = y + self.t["decoder.lstm_gate_m.g"] * (self.t["decoder.lstm_proj.weight"] @ state["h"])
        if "lang_dec.weight" in self.t:
            y = y + self.t["lang_dec.weight"][self.language]
        return self.t["joiner.decoder_proj.weight"] @ y + self.t["joiner.decoder_proj.bias"]

    def greedy(self, encoded: np.ndarray) -> list[list[int]]:
        """[token, frame] pairs for an encoder output [frames, size]."""
        frames = encoded @ self.t["joiner.encoder_proj.weight"].T + self.t["joiner.encoder_proj.bias"]
        output = self.t["joiner.output_linear.weight"][self.allowed]
        bias = self.t["joiner.output_linear.bias"][self.allowed]
        durations = self.t.get("joiner.duration_linear.weight")
        state, tokens, frame, repeats = self.initial(), [], 0, 0
        decoded = self.decode(state)
        while frame < len(frames):
            joined = np.tanh(frames[frame] + decoded)
            token = int(self.allowed[np.argmax(output @ joined + bias)])
            if token:
                tokens.append([token, frame])
                state = self.read(state, token)
                decoded = self.decode(state)
                repeats += 1
            if durations is None:
                step = 1 if token == 0 or repeats == MAXIMUM_SYMBOLS else 0
            else:
                scores = durations @ joined + self.t["joiner.duration_linear.bias"]
                step = int(np.argmax(scores)) if token else 1 + int(np.argmax(scores[1:]))
                if step == 0 and repeats == MAXIMUM_ZERO_DURATIONS:
                    step = 1
            if step:
                repeats = 0
            frame += step
        return tokens
