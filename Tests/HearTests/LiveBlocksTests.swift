import AVFoundation
import Foundation
import Testing

@testable import hear

struct LiveBlocksTests {
    /// The samples that `--live` gives the analyzer for a file with these Int16 channels.
    private func liveSamples(of channels: [[Int16]]) async throws -> [Int16] {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(
            "hear-test-\(UUID()).wav"
        )
        defer { try? FileManager.default.removeItem(at: url) }
        do {
            let layout = kAudioChannelLayoutTag_DiscreteInOrder | UInt32(channels.count)
            let format = AVAudioFormat(
                commonFormat: .pcmFormatInt16,
                sampleRate: 16_000,
                interleaved: true,
                channelLayout: try #require(AVAudioChannelLayout(layoutTag: layout))
            )
            let frames = channels[0].count
            let buffer = try #require(
                AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames))
            )
            buffer.frameLength = AVAudioFrameCount(frames)
            let samples = try #require(buffer.int16ChannelData?[0])
            for (index, channel) in channels.enumerated() {
                for frame in 0 ..< frames { samples[frame * channels.count + index] = channel[frame] }
            }
            let file = try AVAudioFile(
                forWriting: url,
                settings: format.settings,
                commonFormat: .pcmFormatInt16,
                interleaved: true
            )
            try file.write(from: buffer)
        }
        var mixed: [Int16] = []
        for try await input in try LiveBlocks(url.path) {
            let block = input.buffer
            #expect(block.format.channelCount == 1)
            #expect(block.format.commonFormat == .pcmFormatInt16)
            let samples = try #require(block.int16ChannelData?[0])
            for frame in 0 ..< Int(block.frameLength) { mixed.append(samples[frame]) }
        }
        return mixed
    }

    /// Two and a half blocks of samples from silence to full scale, with both signs.
    private let ramp = (0 ..< 4_000).map { Int16(clamping: ($0 - 2_000) * 17) }

    /// `AnalyzerInput` traps on more than one channel.
    @Test(arguments: [1, 2, 4]) func keepsTheSamplesOfEqualChannels(count: Int) async throws {
        let samples = try await liveSamples(of: Array(repeating: ramp, count: count))
        #expect(samples == ramp)
    }

    @Test(arguments: [2, 4]) func averagesAllChannels(count: Int) async throws {
        let silence = [Int16](repeating: 0, count: ramp.count)
        let samples = try await liveSamples(of: Array(repeating: silence, count: count - 1) + [ramp])
        #expect(samples == ramp.map { Int16((Double($0) / Double(count)).rounded()) })
    }

    @Test(arguments: [2, 4]) func keepsFullScaleSamples(count: Int) async throws {
        for sample in [Int16.min, .max] {
            let channel = [Int16](repeating: sample, count: 1_600)
            let samples = try await liveSamples(of: Array(repeating: channel, count: count))
            #expect(samples == channel)
        }
    }
}
