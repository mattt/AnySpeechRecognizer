import Foundation
import Testing

@testable import AnySpeechRecognizer

/// A custom provider that reports a fixed availability for every request,
/// and whose volatile results use assets that only improve them.
struct OptionalAssetModel: SpeechRecognitionModel {
    let modelID = "test/optional-assets"
    let capabilities = SpeechRecognitionCapabilities(
        transcription: .init(reportingOptions: [.volatileResults]),
        liveInput: true
    )
    let base: SpeechRecognitionAvailability
    let executor = FakeExecutor()

    func makeExecutor() -> any SpeechRecognitionExecutor { executor }
    func availability(for request: SpeechRecognitionRequest) async
        -> SpeechRecognitionAvailability
    {
        base
    }
    func assetStatus(for request: SpeechRecognitionRequest) async -> AssetInventory.Status {
        let status = AssetInventory.Status(base)
        return request.includesVolatileResults && status == .installed ? .supported : status
    }
}

@Test func nativeStatusesConvertByName() {
    #expect(AssetInventory.Status(Speech.AssetInventory.Status.unsupported) == .unsupported)
    #expect(AssetInventory.Status(Speech.AssetInventory.Status.downloading) == .downloading)
    #expect(AssetInventory.Status(Speech.AssetInventory.Status.supported) == .supported)
    #expect(AssetInventory.Status(Speech.AssetInventory.Status.installed) == .installed)
}

@Test func optionalAssetsDoNotBlockAnalysis() async throws {
    let model = OptionalAssetModel(base: .available)
    let live = SpeechTranscriber(model: model, reportingOptions: [.volatileResults])
    #expect(await AssetInventory.status(forModules: [live]) == .supported)
    #expect(
        await AssetInventory.status(forModules: [SpeechTranscriber(model: model)]) == .installed
    )
    let analyzer = SpeechAnalyzer(modules: [live])
    try await analyzer.prepareToAnalyze(in: nil)
    #expect(await model.executor.prepareCount == 1)
    await analyzer.cancelAndFinishNow()
}

@Test(arguments: [
    (
        SpeechRecognitionAvailability.UnavailableReason.assetsNotInstalled,
        SpeechRecognitionError.Kind.missingAssets
    ),
    (.assetsInstalling, .missingAssets),
    (.unsupportedHardware, .unavailableProvider),
    (.unsupportedLanguage, .unsupportedLanguage),
])
func unavailableRequestsFailBeforePreparation(
    reason: SpeechRecognitionAvailability.UnavailableReason,
    kind: SpeechRecognitionError.Kind
) async throws {
    let model = OptionalAssetModel(base: .unavailable(reason))
    let analyzer = SpeechAnalyzer(modules: [
        SpeechTranscriber(model: model, reportingOptions: [.volatileResults])
    ])
    await #expect {
        try await analyzer.prepareToAnalyze(in: nil)
    } throws: { error in
        (error as? SpeechRecognitionError)?.kind == kind
    }
    #expect(await model.executor.prepareCount == 0)
    await analyzer.cancelAndFinishNow()
}

@Test func installingAssetsFailWithInstructions() async throws {
    let model = OptionalAssetModel(base: .unavailable(.assetsInstalling))
    let analyzer = SpeechAnalyzer(modules: [SpeechTranscriber(model: model)])
    let error = try #require(
        await #expect(throws: SpeechRecognitionError.self) {
            try await analyzer.prepareToAnalyze(in: nil)
        }
    )
    #expect(error.kind == .missingAssets)
    #expect(error.message.contains("downloadAndInstall()"))
    #expect(await model.executor.prepareCount == 0)
    await analyzer.cancelAndFinishNow()
}

@Test func installingDiarizationAssetsFailBeforePreparation() async throws {
    var model = FakeDiarizationModel(executor: FakeDiarizationExecutor())
    model.availability = .unavailable(.assetsInstalling)
    let analyzer = SpeechAnalyzer(modules: [SpeakerDiarizer(model: model)])
    await #expect {
        try await analyzer.prepareToAnalyze(in: nil)
    } throws: { error in
        (error as? SpeechRecognitionError)?.kind == .missingAssets
    }
    #expect(await model.executor.prepareCount == 0)
    await analyzer.cancelAndFinishNow()
}
