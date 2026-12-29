# SPDX-License-Identifier: Apache-2.0
"""The log-mel features of TinyASR, a NumPy reference for the Swift implementation.

It follows `src/fbank.rs` (Apache 2.0), which computes Kaldi's filterbank: a 25 ms Povey window every 10 ms,
the DC offset removed, pre-emphasis of 0.97, a 512-point power spectrum, and 80 mel bins from 20 Hz to 7600 Hz.
Frame i is centered on sample 160 i + 80, and the audio is mirrored at both ends.
"""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16_000
BINS = 80
WINDOW = 400
HOP = 160
FFT = 512


def frame_count(samples: int) -> int:
    return (samples + HOP // 2) // HOP


def _mel(frequency):
    return 1127.0 * np.log1p(np.asarray(frequency, dtype=np.float64) / 700.0)


def filterbank() -> np.ndarray:
    """[80, 256]: the last bin of the spectrum, at 8 kHz, has no weight."""
    low, high = _mel(20.0), _mel(7600.0)
    delta = (high - low) / (BINS + 1)
    mel = _mel(np.arange(FFT // 2) * SAMPLE_RATE / FFT)
    left = low + np.arange(BINS)[:, None] * delta
    center, right = left + delta, left + 2 * delta
    weights = np.where(mel <= center, (mel - left) / (center - left), (right - mel) / (right - center))
    return np.where((mel > left) & (mel < right), weights, 0.0).astype(np.float32)


def window() -> np.ndarray:
    phase = 2 * np.pi * np.arange(WINDOW) / (WINDOW - 1)
    return ((0.5 - 0.5 * np.cos(phase)) ** 0.85).astype(np.float32)


def log_mel(audio: np.ndarray) -> np.ndarray:
    """[frames, 80] features of 16 kHz mono samples in [-1, 1]."""
    audio = np.asarray(audio, dtype=np.float32)
    count, samples = frame_count(len(audio)), len(audio)
    if count == 0:
        return np.zeros((0, BINS), dtype=np.float32)
    index = np.arange(count)[:, None] * HOP + HOP // 2 - WINDOW // 2 + np.arange(WINDOW)
    while ((index < 0) | (index >= samples)).any():
        index = np.where(index < 0, -index - 1, index)
        index = np.where(index >= samples, 2 * samples - 1 - index, index)
    frames = audio[index]
    frames = frames - frames.mean(axis=1, keepdims=True)
    previous = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    frames = (frames - 0.97 * previous) * window()
    power = np.abs(np.fft.rfft(frames, FFT, axis=1))[:, : FFT // 2] ** 2
    energies = power.astype(np.float32) @ filterbank().T
    return np.log(np.maximum(energies, np.finfo(np.float32).eps))
