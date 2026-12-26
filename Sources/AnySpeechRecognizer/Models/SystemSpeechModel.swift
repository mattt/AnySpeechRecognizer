import AVFoundation
import CoreMedia
import Foundation
import Speech

/// Immutable configuration for Apple's OS-managed speech models.
///
/// Modules with this model run on Apple's native analyzer.
/// All Apple-backed modules in one ``SpeechAnalyzer-15uy6`` share one native analyzer,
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
        languageControl: true,
        contextualStrings: true
    )

    /// The native locale and asset inventory queries that the model makes.
    let native: NativeSpeechQueries

    /// Creates an Apple model configuration without loading or downloading assets.
    /// - Parameter locale: The recognition locale.
    public init(locale: Locale) { self.init(locale: locale, native: .speech) }

    /// Creates a configuration with specific native queries, for tests.
    init(locale: Locale, native: NativeSpeechQueries) {
        self.locale = locale
        self.native = native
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
        if case .transcription = request, !native.isTranscriptionAvailable() {
            return .unavailable(.unsupportedHardware)
        }
        guard let supported = await native.supportedLocale(locale, request) else {
            return .unavailable(.unsupportedLanguage)
        }
        let status = await native.status([nativeModule(for: request)])
        // Speech reports `supported` for assets that are on the device
        // while the app holds no reservation for their locale.
        if status == .supported, await isInstalled(supported, for: request) { return .available }
        return Self.availability(status)
    }

    /// Whether the assets of a supported locale for a request's kind of module are on the device.
    private func isInstalled(_ supported: Locale, for request: SpeechRecognitionRequest) async
        -> Bool
    {
        let identifier = supported.identifier(.bcp47)
        return await native.installedLocales(request).contains {
            $0.identifier(.bcp47) == identifier
        }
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
        let transcribes = requests.contains { request in
            if case .transcription = request { true } else { false }
        }
        if transcribes, !native.isTranscriptionAvailable() {
            throw SpeechRecognitionError.unavailableProvider(
                "Apple Speech is unavailable on this device."
            )
        }
        let modules = requests.map(nativeModule(for:))
        guard !modules.isEmpty else { return nil }
        return try await native.installationRequest(modules)
    }

    public func diagnostics() async -> SpeechRecognitionDiagnostics {
        // A locale that Speech supports only for dictation still has an effective locale.
        var effective = await native.supportedLocale(locale, .transcription(.init()))
        if effective == nil {
            effective = await native.supportedLocale(locale, .dictation(.init()))
        }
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

/// The native locale and asset inventory queries that ``SystemSpeechModel`` makes.
/// Tests replace them to record the native modules without asking Speech.
struct NativeSpeechQueries: Sendable {
    /// Whether the device supports Speech's transcriber.
    /// Speech has no such query for its dictation transcriber.
    var isTranscriptionAvailable: @Sendable () -> Bool = { Speech.SpeechTranscriber.isAvailable }
    /// Returns the locale that a request's kind of module supports
    /// and that is equivalent to a locale, if any.
    let supportedLocale: @Sendable (Locale, SpeechRecognitionRequest) async -> Locale?
    /// Reports the combined status of native modules without downloading.
    let status: @Sendable ([any Speech.SpeechModule]) async -> Speech.AssetInventory.Status
    /// Returns the locales whose assets for a request's kind of module are on the device.
    let installedLocales: @Sendable (SpeechRecognitionRequest) async -> [Locale]
    /// Creates one installation request for native modules, or returns `nil`.
    let installationRequest: @Sendable ([any Speech.SpeechModule]) async throws -> AssetInstallationRequest?

    /// Apple's Speech framework.
    static let speech = NativeSpeechQueries(
        supportedLocale: { locale, request in
            switch request {
            case .transcription:
                await Speech.SpeechTranscriber.supportedLocale(equivalentTo: locale)
            case .dictation:
                await Speech.DictationTranscriber.supportedLocale(equivalentTo: locale)
            }
        },
        status: { await Speech.AssetInventory.status(forModules: $0) },
        installedLocales: { request in
            switch request {
            case .transcription: await Speech.SpeechTranscriber.installedLocales
            case .dictation: await Speech.DictationTranscriber.installedLocales
            }
        },
        installationRequest: { modules in
            try await Speech.AssetInventory.assetInstallationRequest(supporting: modules)
                .map(AssetInstallationRequest.init(native:))
        }
    )
}

/// Rejects direct use; Apple-backed modules run on the analyzer's native engine.
private struct SystemSpeechExecutor: SpeechRecognitionExecutor {
    func prepare(_ preparation: SpeechRecognitionPreparation) async throws {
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
