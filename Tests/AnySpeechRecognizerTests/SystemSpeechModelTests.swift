import Foundation
import Speech
import Synchronization
import Testing

@testable import AnySpeechRecognizer

/// The native modules that `SystemSpeechModel` passes to Apple's asset inventory,
/// recorded by a test double that never asks Speech for locale support, status,
/// or installation.
/// The double supports every locale, so module selection runs even for `tlh-KL`,
/// which Apple's locale list does not include.
/// The model still asks Speech whether the hardware is supported,
/// which reads no assets and downloads nothing.
@Suite(.enabled(if: Speech.SpeechTranscriber.isAvailable))
struct SystemSpeechModelTests {
    /// Records the kind of each native module in each inventory call.
    final class Recorder: Sendable {
        private let calls = Mutex<[[String]]>([])

        var recorded: [[String]] { calls.withLock { $0 } }

        func record(_ modules: [any Speech.SpeechModule]) {
            let kinds = modules.map { module in
                switch module {
                case is Speech.DictationTranscriber: "dictation"
                case is Speech.SpeechTranscriber: "transcription"
                default: "other"
                }
            }
            calls.withLock { $0.append(kinds) }
        }

        /// Queries that support every locale, record their modules,
        /// and report them installed, so the modules differ only in kind.
        var native: NativeSpeechQueries {
            NativeSpeechQueries(
                supportedLocale: { locale, _ in locale },
                status: { [self] modules in
                    record(modules)
                    return .installed
                },
                installedLocales: { _ in [] },
                installationRequest: { [self] modules in
                    record(modules)
                    return AssetInstallationRequest(progress: Progress(totalUnitCount: 1)) {}
                }
            )
        }
    }

    let locale = Locale(identifier: "tlh-KL")
    let transcription = SpeechRecognitionRequest.transcription(.init())
    let dictation = SpeechRecognitionRequest.dictation(.init())

    @Test func queriesTheRequestedModule() async {
        let recorder = Recorder()
        let model = SystemSpeechModel(locale: locale, native: recorder.native)
        #expect(await model.availability(for: dictation) == .available)
        #expect(await model.availability(for: transcription) == .available)
        #expect(recorder.recorded == [["dictation"], ["transcription"]])
    }

    @Test func installsEveryRequestedModuleInOneRequest() async throws {
        let recorder = Recorder()
        let model = SystemSpeechModel(locale: locale, native: recorder.native)
        #expect(
            try await model.assetInstallationRequest(supporting: [transcription, dictation])
                != nil
        )
        #expect(recorder.recorded == [["transcription", "dictation"]])
        #expect(try await model.assetInstallationRequest(supporting: []) == nil)
        #expect(recorder.recorded.count == 1)
    }

    /// Speech reports hardware support for its transcriber only,
    /// so a device without it can still support dictation.
    @Test func checksTheHardwareForTranscriptionOnly() async throws {
        let recorder = Recorder()
        var native = recorder.native
        native.isTranscriptionAvailable = { false }
        let model = SystemSpeechModel(locale: locale, native: native)
        #expect(await model.availability(for: dictation) == .available)
        #expect(await model.availability(for: transcription) == .unavailable(.unsupportedHardware))
        #expect(try await model.assetInstallationRequest(supporting: [dictation]) != nil)
        for requests in [[transcription], [dictation, transcription]] {
            let error = await #expect(throws: SpeechRecognitionError.self) {
                try await model.assetInstallationRequest(supporting: requests)
            }
            #expect(error?.kind == .unavailableProvider)
        }
        #expect(recorder.recorded == [["dictation"], ["dictation"]])
    }

    /// Speech reports `supported` for assets that are on the device
    /// while the app holds no reservation for their locale.
    @Test func reportsInstalledAssetsWithoutAReservationAsAvailable() async {
        let installed = Mutex<[Locale]>([Locale(identifier: "en_US")])
        let model = SystemSpeechModel(
            locale: Locale(identifier: "en-US"),
            native: NativeSpeechQueries(
                supportedLocale: { _, _ in Locale(identifier: "en_US") },
                status: { _ in .supported },
                installedLocales: { _ in installed.withLock { $0 } },
                installationRequest: { _ in nil }
            )
        )
        for request in [transcription, dictation] {
            #expect(await model.availability(for: request) == .available)
            #expect(await model.assetStatus(for: request) == .installed)
        }
        installed.withLock { $0 = [Locale(identifier: "en_GB")] }
        for request in [transcription, dictation] {
            #expect(await model.availability(for: request) == .unavailable(.assetsNotInstalled))
            #expect(await model.assetStatus(for: request) == .supported)
        }
    }

    /// Speech supports dictation in locales that it does not support for transcription,
    /// such as `pl_PL` in OS 26.
    @Test func checksADictationLocaleAgainstDictation() async {
        let polish = Locale(identifier: "pl_PL")
        guard await Speech.SpeechTranscriber.supportedLocale(equivalentTo: polish) == nil,
            await Speech.DictationTranscriber.supportedLocale(equivalentTo: polish) != nil
        else { return }
        let model = SystemSpeechModel(locale: polish)
        #expect(await model.availability(for: dictation) != .unavailable(.unsupportedLanguage))
        #expect(await model.availability(for: transcription) == .unavailable(.unsupportedLanguage))
        #expect(await model.diagnostics().effectiveLocale == "pl_PL")
    }
}
