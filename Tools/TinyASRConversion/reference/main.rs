// SPDX-License-Identifier: Apache-2.0
//! Usage: reference parts|file <pack.tzf> <silero_vad.onnx> <list> <output directory>
//! A line of the list is an identifier, the language, and a file of 16 kHz float32 samples, separated by tabs.
//! `parts` writes the features and the encoder output of each segment, and prints its tokens as JSON.
//! `file` prints the words of each recording, with their times.
use std::fs;

fn samples(path: &str) -> Vec<f32> {
    fs::read(path).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn save(path: String, values: &[f32]) {
    fs::write(path, values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let models = tinyasr::Models::load_file(&args[2], &args[3]).unwrap();
    for line in fs::read_to_string(&args[4]).unwrap().lines() {
        let fields: Vec<&str> = line.split('\t').collect();
        let (id, audio) = (fields[0], samples(fields[2]));
        let started = std::time::Instant::now();
        if args[1] == "file" {
            let mut words = Vec::new();
            let mut run = tinyasr::Transcription::new(&models, fields[1], tinyasr::DEFAULT_BEAM).unwrap();
            run.push(&audio);
            run.finish();
            while let Some(piece) = run.next() {
                words.extend(piece);
            }
            let seconds = started.elapsed().as_secs_f64();
            let words: Vec<String> =
                words.iter().map(|w| format!("[{:?},{:.3},{:.3},{}]", w.text, w.start, w.end, w.join)).collect();
            println!("{{\"id\":{id:?},\"seconds\":{seconds:.4},\"words\":[{}]}}", words.join(","));
        } else {
            let lang = models.langs().iter().position(|code| *code == fields[1]).unwrap();
            save(format!("{}/{id}.features", args[5]), &models.reference_features(&audio));
            let started = std::time::Instant::now();
            let (encoded, frames) = models.reference_encode(&audio, lang).unwrap();
            let seconds = started.elapsed().as_secs_f64();
            save(format!("{}/{id}.encoded", args[5]), &encoded);
            let greedy = models.reference_search(&encoded, frames, lang, 1);
            let beam = models.reference_search(&encoded, frames, lang, 4);
            let head = models.reference_head(&encoded, frames, lang).map_or("null".into(), |p| p.to_string());
            let list = |t: Vec<(u32, u32)>| format!("{:?}", t.iter().map(|t| [t.0, t.1]).collect::<Vec<_>>());
            println!(
                "{{\"id\":{id:?},\"encoder_seconds\":{seconds:.5},\"greedy\":{},\"beam\":{},\"head\":{head}}}",
                list(greedy), list(beam)
            );
        }
    }
}
