import AVFoundation
import CoreMedia
import Foundation
import Testing

@testable import AnySpeechRecognizer

@Test func modelsReportWhetherTheyApplyContextualStrings() {
    // Only these models read the strings; the others use the default `setContext(_:)`.
    #expect(SystemSpeechModel(locale: Locale(identifier: "en-US")).capabilities.contextualStrings)
    #expect(OpenAISpeechModel(model: "gpt-4o-transcribe").capabilities.contextualStrings)
    #expect(GeminiSpeechModel(apiKey: "", model: "m").capabilities.contextualStrings)
    #expect(!ParakeetSpeechModel().capabilities.contextualStrings)
    #expect(!QwenSpeechModel().capabilities.contextualStrings)
    #expect(!CohereSpeechModel().capabilities.contextualStrings)
    let tinyASR = TinyASRSpeechModel(language: .init(identifier: "en"))
    #expect(!tinyASR.capabilities.contextualStrings)
    #expect(!SpeechRecognitionCapabilities().contextualStrings)
}

@Test func diagnosticsListContextualStrings() {
    let applies = SpeechRecognitionDiagnostics(
        provider: "test",
        modelID: "test/fake",
        computeConfiguration: "cpu",
        capabilities: .init(contextualStrings: true)
    )
    let ignores = SpeechRecognitionDiagnostics(
        provider: "test",
        modelID: "test/fake",
        computeConfiguration: "cpu",
        capabilities: .init()
    )
    #expect(applies.supportedOptions.contains("contextualStrings"))
    #expect(!ignores.supportedOptions.contains("contextualStrings"))
}

@Test func modelThatIgnoresContextualStringsAcceptsThem() async throws {
    let executor = FakeExecutor(snapshots: [snapshot()])
    let model = FakeModel(executor: executor)
    #expect(!model.capabilities.contextualStrings)
    let transcriber = SpeechTranscriber(model: model)
    let analyzer = SpeechAnalyzer(modules: [transcriber])
    let context = AnalysisContext()
    context.contextualStrings[.general] = ["AnySpeechRecognizer"]
    try await analyzer.setContext(context)
    let (url, file) = try audioFile()
    defer { try? FileManager.default.removeItem(at: url) }
    async let results = collect(transcriber)
    let end = try await analyzer.analyzeSequence(from: file)
    if let end { try await analyzer.finalizeAndFinish(through: end) }
    #expect(try await results.count == 1)
}

@Test func capabilityInitializersAreFunctionValues() {
    let expected = SpeechRecognitionCapabilities(
        transcription: .init(),
        dictation: .init(),
        liveInput: true,
        languageControl: true
    )
    // The initializer of version 0.4, which does not take contextual strings.
    let typed:
        (
            SpeechRecognitionCapabilities.Transcription?,
            SpeechRecognitionCapabilities.Dictation?, Bool, Bool
        ) -> SpeechRecognitionCapabilities = SpeechRecognitionCapabilities.init
    let untyped = SpeechRecognitionCapabilities.init(
        transcription:
        dictation:
        liveInput:
        languageControl:
    )
    for make in [typed, untyped] {
        let capabilities = make(.init(), .init(), true, true)
        #expect(capabilities == expected)
        #expect(!capabilities.contextualStrings)
    }

    let typedWithStrings:
        (
            SpeechRecognitionCapabilities.Transcription?,
            SpeechRecognitionCapabilities.Dictation?, Bool, Bool, Bool
        ) -> SpeechRecognitionCapabilities = SpeechRecognitionCapabilities.init
    let untypedWithStrings = SpeechRecognitionCapabilities.init(
        transcription:
        dictation:
        liveInput:
        languageControl:
        contextualStrings:
    )
    for make in [typedWithStrings, untypedWithStrings] {
        #expect(make(.init(), .init(), true, true, false) == expected)
        #expect(make(.init(), .init(), true, true, true).contextualStrings)
    }
}
