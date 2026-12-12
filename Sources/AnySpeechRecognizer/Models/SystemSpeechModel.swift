import AVFoundation
import CoreMedia
import Foundation
import Speech

/// Immutable configuration for Apple's OS-managed speech models.
///
/// Modules with this model run on Apple's native analyzer.
/// All Apple-backed modules in one ``SpeechAnalyzer`` share one native analyzer,
/// so native behavior across modules is preserved.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public struct SystemSpeechModel: SpeechRecognitionModel {
    /// The requested recognition locale.
    public let locale: Locale
    public var modelID: String { "apple/speech/\(locale.identifier)" }
    public let capabilities = SpeechRecognitionCapabilities(
        transcription: .all,
        dictation: .all,
        liveInput: true,
        languageControl: true
    )

    /// The native asset inventory that status queries and installation requests use.
    let inventory: NativeAssetInventory

    /// Creates an Apple model configuration without loading or downloading assets.
    /// - Parameter locale: The recognition locale.
    public init(locale: Locale) { self.init(locale: locale, inventory: .speech) }

    /// Creates a configuration with a specific native inventory, for tests.
    init(locale: Locale, inventory: NativeAssetInventory) {
        self.locale = locale
        self.inventory = inventory
    }

    /// Returns an executor that rejects use outside an analyzer.
    /// The analyzer drives Apple-backed modules through Apple's native analyzer instead.
    public func makeExecutor() -> any SpeechRecognitionExecutor { SystemSpeechExecutor() }

    func nativeModule(for request: SpeechRecognitionRequest) -> any Speech.SpeechModule {
        switch request {
        case .transcription(let configuration):
            Speech.SpeechTranscriber(
                locale: locale,
                transcriptionOptions: configuration.transcriptionOptions,
                reportingOptions: configuration.reportingOptions,
                attributeOptions: configuration.attributeOptions
            )
        case .dictation(let configuration):
            Speech.DictationTranscriber(
                locale: locale,
                contentHints: configuration.contentHints,
                transcriptionOptions: configuration.transcriptionOptions,
                reportingOptions: configuration.reportingOptions,
                attributeOptions: configuration.attributeOptions
            )
        }
    }

    public func compatibleAudioFormats(for request: SpeechRecognitionRequest) async
        -> [AVAudioFormat]
    {
        await nativeModule(for: request).availableCompatibleAudioFormats
    }

    public func availability(for request: SpeechRecognitionRequest) async
        -> SpeechRecognitionAvailability
    {
        guard Speech.SpeechTranscriber.isAvailable else { return .unavailable(.unsupportedHardware) }
        guard await Speech.SpeechTranscriber.supportedLocale(equivalentTo: locale) != nil else {
            return .unavailable(.unsupportedLanguage)
        }
        return Self.availability(await inventory.status([nativeModule(for: request)]))
    }

    static func availability(_ status: Speech.AssetInventory.Status)
        -> SpeechRecognitionAvailability
    {
        switch status {
        case .installed: .available
        case .downloading: .unavailable(.assetsInstalling)
        case .supported: .unavailable(.assetsNotInstalled)
        case .unsupported: .unavailable(.unsupportedLanguage)
        @unknown default: .unavailable(.unsupportedHardware)
        }
    }

    public func assetInstallationRequest(supporting requests: [SpeechRecognitionRequest])
        async throws -> AssetInstallationRequest?
    {
        guard Speech.SpeechTranscriber.isAvailable else {
            throw SpeechRecognitionError.unavailableProvider(
                "Apple Speech is unavailable on this device."
            )
        }
        let modules = requests.map(nativeModule(for:))
        guard !modules.isEmpty else { return nil }
        return try await inventory.installationRequest(modules)
    }

    public func diagnostics() async -> SpeechRecognitionDiagnostics {
        let effective = await Speech.SpeechTranscriber.supportedLocale(equivalentTo: locale)
        return .init(
            provider: "Apple Speech",
            modelID: modelID,
            computeConfiguration: "OS-managed",
            requestedLocale: locale.identifier,
            effectiveLocale: effective?.identifier,
            capabilities: capabilities
        )
    }
}

/// The native asset inventory calls that ``SystemSpeechModel`` makes.
/// Tests replace them to record the native modules without asking Speech.
struct NativeAssetInventory: Sendable {
    /// Reports the combined status of native modules without downloading.
    let status: @Sendable ([any Speech.SpeechModule]) async -> Speech.AssetInventory.Status
    /// Creates one installation request for native modules, or returns `nil`.
    let installationRequest: @Sendable ([any Speech.SpeechModule]) async throws -> AssetInstallationRequest?

    /// Apple's asset inventory.
    static let speech = NativeAssetInventory(
        status: { await Speech.AssetInventory.status(forModules: $0) },
        installationRequest: { modules in
            try await Speech.AssetInventory.assetInstallationRequest(supporting: modules)
                .map(AssetInstallationRequest.init(native:))
        }
    )
}

/// Rejects direct use; Apple-backed modules run on the analyzer's native engine.
private struct SystemSpeechExecutor: SpeechRecognitionExecutor {
    func prepare(
        request: SpeechRecognitionRequest,
        format: AVAudioFormat,
        context: AnalysisContext
    ) async throws {
        throw SpeechRecognitionError.unsupportedConfiguration(
            "Apple Speech modules run only inside a SpeechAnalyzer."
        )
    }
    func analyze(_ input: SpeechAnalysisInput, results: SpeechRecognitionResultSink) async throws {
        throw CancellationError()
    }
    func finalize(through time: CMTime) async throws { throw CancellationError() }
    func cancel() async {}
}
