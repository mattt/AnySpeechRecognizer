import Foundation

/// Encodes mono Float32 samples as a 16-bit PCM WAV file.
enum WAVEncoding {
    static func encode(_ samples: [Float], sampleRate: Int) -> Data {
        let dataSize = UInt32(samples.count * 2)
        var data = Data(capacity: 44 + Int(dataSize))
        func append<T: FixedWidthInteger>(_ value: T) {
            withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
        }
        data.append(Data("RIFF".utf8))
        append(UInt32(36) + dataSize)
        data.append(Data("WAVEfmt ".utf8))
        append(UInt32(16))  // The size of the format chunk.
        append(UInt16(1))  // PCM.
        append(UInt16(1))  // One channel.
        append(UInt32(sampleRate))
        append(UInt32(sampleRate * 2))  // Bytes per second.
        append(UInt16(2))  // Bytes per frame.
        append(UInt16(16))  // Bits per sample.
        data.append(Data("data".utf8))
        append(dataSize)
        for sample in samples {
            let clamped = sample.isNaN ? 0 : min(max(sample, -1), 1)
            append(Int16((clamped * Float(Int16.max)).rounded()))
        }
        return data
    }
}
