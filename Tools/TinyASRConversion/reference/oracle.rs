// SPDX-License-Identifier: Apache-2.0
//! Added to a copy of the TinyASR crate by `reference.py`. It exposes the parts of the full-context pass
//! and does not change any computation.
use crate::Models;
use alloc::vec::Vec;

impl Models {
    pub fn reference_features(&self, audio: &[f32]) -> Vec<f32> {
        crate::fbank::Fbank::new().frames(audio, 0, crate::fbank::Fbank::num_frames(audio.len()))
    }
    pub fn reference_encode(&self, audio: &[f32], lang: usize) -> Option<(Vec<f32>, usize)> {
        self.asr.encode_audio(audio, lang)
    }
    pub fn reference_search(&self, encoded: &[f32], frames: usize, lang: usize, beam: usize) -> Vec<(u32, u32)> {
        self.asr.search(encoded, frames, lang, beam, false, None).iter().map(|t| (t.id, t.frame)).collect()
    }
    pub fn reference_head(&self, encoded: &[f32], frames: usize, lang: usize) -> Option<f32> {
        self.asr.head_on(encoded, frames, lang).1
    }
}
