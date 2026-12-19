import CoreML
import Foundation
import Testing

@testable import AnySpeechRecognizer

struct CoreMLCohereEngineTests {
    typealias T = CohereTestSupport
    typealias Interface = CoreMLCohereEngine.ModelInterface

    static func contract2Aligner(
        configuration: CohereModelConfiguration,
        classes: Interface.ShapeConstraint? = nil,
        timestampStates: Interface.ShapeConstraint? = nil,
        boundaryStates: Interface.ShapeConstraint? = nil,
        mel: Interface.ShapeConstraint? = nil,
        melLength: Interface.ShapeConstraint? = .enumerated([[1]]),
        outputs: Set<String> = ["class_logits", "boundary_logits"]
    ) -> Interface {
        let audio = configuration.audio
        let stateRange: Interface.ShapeConstraint = .range([
            1 ... 1, 1 ... audio.tokens,
            configuration.encoderHiddenSize ... configuration.encoderHiddenSize,
        ])
        var inputs: [String: Interface.ShapeConstraint] = [
            "classes": classes ?? .range([1 ... configuration.alignment.classes]),
            "timestamp_states": timestampStates ?? stateRange,
            "boundary_states": boundaryStates ?? stateRange,
            "mel": mel ?? .range([1 ... 1, audio.melBins ... audio.melBins, 1 ... audio.frames]),
        ]
        if let melLength { inputs["mel_length"] = melLength }
        return Interface(inputs: inputs, outputs: outputs)
    }

    /// Selects the shortest window that fits valid frames, at the 5 s, 15 s, and 35 s boundaries,
    /// and when only the 35 s window is available.
    @Test(
        arguments: [
            (501, [501, 1501, 3501], 0),
            (502, [501, 1501, 3501], 1),
            (1_501, [501, 1501, 3501], 1),
            (1_502, [501, 1501, 3501], 2),
            (3_500, [501, 1501, 3501], 2),
            (3_501, [501, 1501, 3501], 2),
            (3_502, [501, 1501, 3501], nil),
            (0, [501, 1501, 3501], nil),
            (501, [3501], 0),
            (502, [3501], 0),
            (1_501, [3501], 0),
            (1_502, [3501], 0),
            (3_500, [3501], 0),
            (3_501, [3501], 0),
            (3_502, [3501], nil),
        ] as [(Int, [Int], Int?)]
    )
    func selectsShortestWindowThatFits(validFrameCount: Int, windows: [Int], expected: Int?) {
        let index = CoreMLCohereEngine.windowIndex(for: validFrameCount, in: windows)
        #expect(index == expected)
    }

    /// A short segment after a long segment zeroes the unused cross-attention cache entries
    /// and masks both unused cross-attention tokens and the full causal mask.
    @Test func zeroesAndMasksUnusedCacheAfterLongSegment() throws {
        let configuration = T.configuration()
        let (layers, heads, stateTokens, headSize) = (2, 2, configuration.audio.tokens, 4)
        let state = try MLMultiArray(
            shape: [1, NSNumber(value: heads), NSNumber(value: stateTokens), NSNumber(value: headSize)],
            dataType: .float16
        )
        let crossMask = try MLMultiArray(
            shape: [1, 1, 1, NSNumber(value: stateTokens)],
            dataType: .float32
        )
        let causalMask = try MLMultiArray(
            shape: [1, 1, 1, NSNumber(value: configuration.contextLength)],
            dataType: .float32
        )

        func makeSource(tokens: Int, base: UInt16) throws -> MLMultiArray {
            let array = try MLMultiArray(
                shape: [
                    NSNumber(value: layers), NSNumber(value: heads),
                    NSNumber(value: tokens), NSNumber(value: headSize),
                ],
                dataType: .float16
            )
            array.withUnsafeMutableBytes { bytes, strides in
                let values = bytes.assumingMemoryBound(to: UInt16.self)
                for layer in 0 ..< layers {
                    for head in 0 ..< heads {
                        for token in 0 ..< tokens {
                            for index in 0 ..< headSize {
                                let offset =
                                    layer * strides[0] + head * strides[1] + token * strides[2]
                                    + index * strides[3]
                                values[offset] =
                                    base &+ UInt16((layer * 100 + head * 10 + index + token) % 251 + 1)
                            }
                        }
                    }
                }
            }
            return array
        }

        // First segment: 3,500 valid frames -> 3,501-frame window (438 tokens).
        let longIndex = try #require(
            CoreMLCohereEngine.windowIndex(for: 3_500, in: configuration.audio.windows)
        )
        let longWindow = configuration.audio.windows[longIndex]
        #expect(longWindow == 3_501)
        let longTokens = configuration.tokenCount(frames: longWindow)
        let longSource = try makeSource(tokens: longTokens, base: 0x3C00)
        CoreMLCohereEngine.copy(longSource, at: 1, to: state)
        CoreMLCohereEngine.resetMasks(
            crossMask: crossMask,
            causalMask: causalMask,
            validTokenCount: configuration.tokenCount(frames: 3_500)
        )
        // Simulate three decoded tokens in the long segment.
        for position in 0 ..< 3 { causalMask[position] = 0 }

        // Second segment: 400 valid frames -> 501-frame window (63 window tokens, 50 valid tokens).
        let shortIndex = try #require(
            CoreMLCohereEngine.windowIndex(for: 400, in: configuration.audio.windows)
        )
        let shortWindow = configuration.audio.windows[shortIndex]
        #expect(shortWindow == 501)
        let shortTokens = configuration.tokenCount(frames: shortWindow)
        let validShortTokens = configuration.tokenCount(frames: 400)
        #expect(shortTokens == 63)
        #expect(validShortTokens == 50)
        let shortSource = try makeSource(tokens: shortTokens, base: 0x4000)
        CoreMLCohereEngine.copy(shortSource, at: 1, to: state)
        CoreMLCohereEngine.resetMasks(
            crossMask: crossMask,
            causalMask: causalMask,
            validTokenCount: validShortTokens
        )

        let sourceStrides = shortSource.strides.map(\.intValue)
        shortSource.withUnsafeBytes { sourceBytes in
            let expected = sourceBytes.assumingMemoryBound(to: UInt16.self)
            state.withUnsafeBytes { stateBytes in
                let actual = stateBytes.assumingMemoryBound(to: UInt16.self)
                let stateStrides = state.strides.map(\.intValue)
                for head in 0 ..< heads {
                    for token in 0 ..< stateTokens {
                        for index in 0 ..< headSize {
                            let stateOffset =
                                head * stateStrides[1] + token * stateStrides[2]
                                + index * stateStrides[3]
                            if token < shortTokens {
                                let sourceOffset =
                                    1 * sourceStrides[0] + head * sourceStrides[1]
                                    + token * sourceStrides[2] + index * sourceStrides[3]
                                #expect(actual[stateOffset] == expected[sourceOffset])
                            } else {
                                #expect(actual[stateOffset] == 0)
                            }
                        }
                    }
                }
            }
        }
        crossMask.withUnsafeBufferPointer(ofType: Float.self) { mask in
            for index in mask.indices {
                let expected: Float =
                    index < validShortTokens ? 0 : CoreMLCohereEngine.maskedValue
                #expect(mask[index] == expected)
            }
        }
        causalMask.withUnsafeBufferPointer(ofType: Float.self) { mask in
            #expect(mask.allSatisfy { $0 == CoreMLCohereEngine.maskedValue })
        }
    }

    /// Loads one encoder per window when the first encoder's shapes match `audio.windows`.
    @Test func loadsOneEncoderPerMatchingWindow() throws {
        // Unsorted enumerated shapes, as Core ML writes them when 35 s is the default.
        let nanoConfig = T.configuration(windows: [501, 1501, 3501])
        let nanoEncoder = Interface(inputs: [
            "mel": .enumerated([[1, 128, 3501], [1, 128, 501], [1, 128, 1501]])
        ])
        var nanoLoads = 0
        let nanoEncoders = try CoreMLCohereEngine.loadEncoders(
            configuration: nanoConfig,
            load: {
                nanoLoads += 1
                return nanoEncoder
            },
            interface: { $0 }
        )
        #expect(nanoLoads == 3)
        #expect(nanoEncoders.count == 3)

        // Fixed-shape 35 s encoder.
        let fixedConfig = T.configuration(windows: [3501])
        let fixedEncoder = Interface(inputs: ["mel": .fixed([1, 128, 3501])])
        var fixedLoads = 0
        let fixedEncoders = try CoreMLCohereEngine.loadEncoders(
            configuration: fixedConfig,
            load: {
                fixedLoads += 1
                return fixedEncoder
            },
            interface: { $0 }
        )
        #expect(fixedLoads == 1)
        #expect(fixedEncoders.count == 1)
    }

    /// Rejects mismatched `audio.windows` after loading only the first encoder, naming
    /// `audio.windows` and the encoder's expected sizes.
    @Test func rejectsWindowMismatchBeforeLoadingAdditionalEncoders() throws {
        // Pathological list of 3,501 windows against a 35 s encoder stops after 1 load.
        let manyConfig = T.configuration(windows: Array(1 ... 3501))
        let singleEncoder = Interface(inputs: ["mel": .enumerated([[1, 128, 3501]])])
        var manyLoads = 0
        let manyError = #expect(throws: SpeechRecognitionError.self) {
            _ = try CoreMLCohereEngine.loadEncoders(
                configuration: manyConfig,
                load: {
                    manyLoads += 1
                    return singleEncoder
                },
                interface: { $0 }
            )
        }
        #expect(manyLoads == 1)
        #expect(manyError?.kind == .missingAssets)
        #expect(manyError?.message.contains("audio.windows") == true)
        #expect(manyError?.message.contains("[3501]") == true)

        // Omitting Nano's short windows fails instead of passing silently.
        let omittedConfig = T.configuration(windows: [3501])
        let nanoEncoder = Interface(inputs: [
            "mel": .enumerated([[1, 128, 3501], [1, 128, 501], [1, 128, 1501]])
        ])
        var omittedLoads = 0
        let omittedError = #expect(throws: SpeechRecognitionError.self) {
            _ = try CoreMLCohereEngine.loadEncoders(
                configuration: omittedConfig,
                load: {
                    omittedLoads += 1
                    return nanoEncoder
                },
                interface: { $0 }
            )
        }
        #expect(omittedLoads == 1)
        #expect(omittedError?.kind == .missingAssets)
        #expect(omittedError?.message.contains("audio.windows") == true)
        #expect(omittedError?.message.contains("[501, 1501, 3501]") == true)

        // Range or wrong mel-bin encoder fails naming `audio.windows`.
        let rangeEncoder = Interface(inputs: [
            "mel": .range([1 ... 1, 128 ... 128, 1 ... 3501])
        ])
        var rangeLoads = 0
        let rangeError = #expect(throws: SpeechRecognitionError.self) {
            _ = try CoreMLCohereEngine.loadEncoders(
                configuration: T.configuration(windows: [501, 1501, 3501]),
                load: {
                    rangeLoads += 1
                    return rangeEncoder
                },
                interface: { $0 }
            )
        }
        #expect(rangeLoads == 1)
        #expect(rangeError?.kind == .missingAssets)
        #expect(rangeError?.message.contains("audio.windows") == true)
    }

    @Test func acceptsContract2Aligner() throws {
        let nanoConfig = T.configuration(windows: [501, 1501, 3501], encoderHiddenSize: 768)
        try CoreMLCohereEngine.validateAligner(
            Self.contract2Aligner(configuration: nanoConfig),
            configuration: nanoConfig
        )
        let fullConfig = T.configuration(windows: [3501], encoderHiddenSize: 1280)
        try CoreMLCohereEngine.validateAligner(
            Self.contract2Aligner(configuration: fullConfig),
            configuration: fullConfig
        )
    }

    /// Rejects contract 1 and mismatched word aligners at load time, naming the incompatible
    /// feature in the `.missingAssets` error.
    @Test func rejectsIncompatibleAlignerFeatures() throws {
        let config = T.configuration(windows: [501, 1501, 3501], encoderHiddenSize: 768)
        let classes = config.alignment.classes

        let cases: [(description: String, aligner: Interface, expected: [String])] = [
            (
                "contract 1 aligner without classes or class_logits",
                Interface(
                    inputs: [
                        "timestamp_states": .fixed([1, 438, 768]),
                        "boundary_states": .fixed([1, 438, 768]),
                        "mel": .fixed([1, 128, 3501]),
                        "mel_length": .fixed([1]),
                    ],
                    outputs: ["ctc_logits", "boundary_logits"]
                ),
                ["classes"]
            ),
            (
                "classes upper limit smaller than configuration",
                Self.contract2Aligner(configuration: config, classes: .range([1 ... (classes - 1)])),
                ["classes", "\(classes - 1)", "\(classes)"]
            ),
            (
                "classes upper limit larger than configuration",
                Self.contract2Aligner(configuration: config, classes: .range([1 ... (classes + 1)])),
                ["classes", "\(classes + 1)", "\(classes)"]
            ),
            (
                "classes fixed shape instead of range",
                Self.contract2Aligner(configuration: config, classes: .fixed([16])),
                ["classes"]
            ),
            (
                "classes lower bound above 1",
                Self.contract2Aligner(configuration: config, classes: .range([2 ... classes])),
                ["classes"]
            ),
            (
                "timestamp_states wrong hidden size",
                Self.contract2Aligner(
                    configuration: config,
                    timestampStates: .range([1 ... 1, 1 ... 438, 1280 ... 1280])
                ),
                ["timestamp_states"]
            ),
            (
                "timestamp_states fixed 35 s window with multi-window config",
                Self.contract2Aligner(
                    configuration: config,
                    timestampStates: .fixed([1, 438, 768])
                ),
                ["timestamp_states"]
            ),
            (
                "boundary_states wrong hidden size",
                Self.contract2Aligner(
                    configuration: config,
                    boundaryStates: .range([1 ... 1, 1 ... 438, 1280 ... 1280])
                ),
                ["boundary_states"]
            ),
            (
                "mel does not accept short windows",
                Self.contract2Aligner(configuration: config, mel: .fixed([1, 128, 3501])),
                ["mel"]
            ),
            (
                "missing class_logits output",
                Self.contract2Aligner(
                    configuration: config,
                    outputs: ["ctc_logits", "boundary_logits"]
                ),
                ["class_logits"]
            ),
            (
                "missing boundary_logits output",
                Self.contract2Aligner(configuration: config, outputs: ["class_logits"]),
                ["boundary_logits"]
            ),
        ]

        for testCase in cases {
            let error = #expect(
                throws: SpeechRecognitionError.self,
                "\(testCase.description)"
            ) {
                try CoreMLCohereEngine.validateAligner(testCase.aligner, configuration: config)
            }
            #expect(error?.kind == .missingAssets, "\(testCase.description)")
            for substring in testCase.expected {
                #expect(
                    error?.message.contains(substring) == true,
                    "\(testCase.description): missing '\(substring)' in \(error?.message ?? "nil")"
                )
            }
        }
    }

    @Test func rejectsIncompatibleDecoderMasks() throws {
        let config = T.configuration()
        let badCausal = Interface(inputs: [
            "causal_mask": .fixed([1, 1, 1, 256]),
            "cross_mask": .fixed([1, 1, 1, config.audio.tokens]),
        ])
        let causalError = #expect(throws: SpeechRecognitionError.self) {
            try CoreMLCohereEngine.validateDecoder(badCausal, configuration: config)
        }
        #expect(causalError?.kind == .missingAssets)
        #expect(causalError?.message.contains("causal_mask") == true)

        let badCross = Interface(inputs: [
            "causal_mask": .fixed([1, 1, 1, config.contextLength]),
            "cross_mask": .fixed([1, 1, 1, 100]),
        ])
        let crossError = #expect(throws: SpeechRecognitionError.self) {
            try CoreMLCohereEngine.validateDecoder(badCross, configuration: config)
        }
        #expect(crossError?.kind == .missingAssets)
        #expect(crossError?.message.contains("cross_mask") == true)
    }
}
