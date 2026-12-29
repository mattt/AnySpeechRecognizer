import Accelerate
import Foundation

/// Computes the log-mel features of TinyASR with Accelerate.
///
/// The features are Kaldi's filterbank as TinyASR's `src/fbank.rs` computes it: a 25 ms Povey window
/// every 10 ms, the mean removed, pre-emphasis of 0.97, a 512-point power spectrum, 80 mel bins from
/// 20 Hz to 7600 Hz, and the natural logarithm. Frame `i` is centered on sample `160 i + 80`, and the
/// audio is mirrored at both ends (`snip_edges = false`).
/// One instance owns scratch buffers and serves one owner.
final class TinyASRFeatures {
    static let binCount = 80
    static let hopLength = 160
    static let windowLength = 400
    static let fftLength = 512
    private static let frequencyCount = fftLength / 2
    private static let preemphasis: Float = 0.97

    private let setup: vDSP_DFT_Setup
    private let window: [Float]
    /// `[frequencyCount × binCount]`, without the last frequency, which has no weight.
    private let filterbank: [Float]
    private var even = [Float](repeating: 0, count: fftLength / 2)
    private var odd = [Float](repeating: 0, count: fftLength / 2)
    private var real = [Float](repeating: 0, count: fftLength / 2)
    private var imaginary = [Float](repeating: 0, count: fftLength / 2)

    init() {
        guard let setup = vDSP_DFT_zrop_CreateSetup(nil, vDSP_Length(Self.fftLength), .FORWARD)
        else { fatalError("Accelerate cannot create a \(Self.fftLength)-point real DFT.") }
        self.setup = setup
        window = (0 ..< Self.windowLength).map {
            let phase = 2 * Double.pi * Double($0) / Double(Self.windowLength - 1)
            return Float(pow(0.5 - 0.5 * cos(phase), 0.85))
        }
        func mel(_ frequency: Double) -> Double { 1127 * log1p(frequency / 700) }
        let low = mel(20)
        let step = (mel(7600) - low) / Double(Self.binCount + 1)
        var filterbank = [Float](repeating: 0, count: Self.frequencyCount * Self.binCount)
        for frequency in 0 ..< Self.frequencyCount {
            let position = (mel(Double(frequency) * 16_000 / Double(Self.fftLength)) - low) / step
            for bin in 0 ..< Self.binCount {
                let weight = min(position - Double(bin), Double(bin + 2) - position)
                filterbank[frequency * Self.binCount + bin] = Float(max(0, weight))
            }
        }
        self.filterbank = filterbank
    }

    deinit { vDSP_DFT_DestroySetup(setup) }

    static func frameCount(sampleCount: Int) -> Int { (sampleCount + hopLength / 2) / hopLength }

    /// The features of 16 kHz samples, `[frames × binCount]`.
    func compute(_ samples: [Float]) -> [Float] {
        let frames = Self.frameCount(sampleCount: samples.count)
        guard frames > 0 else { return [] }
        var power = [Float](repeating: 0, count: frames * Self.frequencyCount)
        var frame = [Float](repeating: 0, count: Self.windowLength)
        for index in 0 ..< frames {
            let start = index * Self.hopLength + (Self.hopLength - Self.windowLength) / 2
            for offset in 0 ..< Self.windowLength {
                var sample = start + offset
                while sample < 0 || sample >= samples.count {
                    sample = sample < 0 ? -sample - 1 : 2 * samples.count - 1 - sample
                }
                frame[offset] = samples[sample]
            }
            vDSP.add(-vDSP.mean(frame), frame, result: &frame)
            for offset in stride(from: Self.windowLength - 1, to: 0, by: -1) {
                frame[offset] -= Self.preemphasis * frame[offset - 1]
            }
            frame[0] -= Self.preemphasis * frame[0]
            vDSP.multiply(frame, window, result: &frame)
            for offset in 0 ..< Self.windowLength / 2 {
                even[offset] = frame[2 * offset]
                odd[offset] = frame[2 * offset + 1]
            }
            vDSP_DFT_Execute(setup, even, odd, &real, &imaginary)
            // Accelerate packs the last frequency beside the first one, and doubles the transform.
            power[index * Self.frequencyCount] = real[0] * real[0] / 4
            for frequency in 1 ..< Self.frequencyCount {
                power[index * Self.frequencyCount + frequency] =
                    (real[frequency] * real[frequency] + imaginary[frequency] * imaginary[frequency])
                    / 4
            }
        }
        var output = [Float](repeating: 0, count: frames * Self.binCount)
        vDSP_mmul(
            power,
            1,
            filterbank,
            1,
            &output,
            1,
            vDSP_Length(frames),
            vDSP_Length(Self.binCount),
            vDSP_Length(Self.frequencyCount)
        )
        vDSP.threshold(output, to: Float.ulpOfOne, with: .clampToThreshold, result: &output)
        vForce.log(output, result: &output)
        return output
    }
}
