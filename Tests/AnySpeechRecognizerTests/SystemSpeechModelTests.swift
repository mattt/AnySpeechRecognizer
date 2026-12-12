import Foundation
import Speech
import Synchronization
import Testing

@testable import AnySpeechRecognizer

/// The native modules that `SystemSpeechModel` passes to Apple's asset inventory,
/// recorded by a test double that never asks Speech for status or installation.
/// The model still asks Speech whether the hardware and the locale are supported,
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

        /// An inventory that records its modules and reports them installed,
        /// so the modules differ only in kind.
        var inventory: NativeAssetInventory {
            NativeAssetInventory(
                status: { [self] modules in
                    record(modules)
                    return .installed
                },
                installationRequest: { [self] modules in
                    record(modules)
                    return AssetInstallationRequest(progress: Progress(totalUnitCount: 1)) {}
                }
            )
        }
    }

    let locale = Locale(identifier: "en-US")
    let transcription = SpeechRecognitionRequest.transcription(.init())
    let dictation = SpeechRecognitionRequest.dictation(.init())

    @Test func queriesTheRequestedModule() async {
        let recorder = Recorder()
        let model = SystemSpeechModel(locale: locale, inventory: recorder.inventory)
        #expect(await model.availability(for: dictation) == .available)
        #expect(await model.availability(for: transcription) == .available)
        #expect(recorder.recorded == [["dictation"], ["transcription"]])
    }

    @Test func installsEveryRequestedModuleInOneRequest() async throws {
        let recorder = Recorder()
        let model = SystemSpeechModel(locale: locale, inventory: recorder.inventory)
        #expect(
            try await model.assetInstallationRequest(supporting: [transcription, dictation])
                != nil
        )
        #expect(recorder.recorded == [["transcription", "dictation"]])
        #expect(try await model.assetInstallationRequest(supporting: []) == nil)
        #expect(recorder.recorded.count == 1)
    }
}
