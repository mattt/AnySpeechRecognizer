import AVFoundation
import Foundation
import Testing

@testable import AnySpeechRecognizer

/// Whether analysis can start with a store in each installation state,
/// with a stub server and a temporary store, without network access.
///
/// The fixture files are not Core ML models, so an executor that prepares fails
/// with a different message; the analyzer's own message shows that it did not prepare.
///
/// Parakeet runs only on Apple silicon; on other Macs, every request reports
/// ``SpeechRecognitionAvailability/UnavailableReason/unsupportedHardware``.
#if arch(arm64)
    @Suite(.timeLimit(.minutes(1)))
    struct ParakeetAvailabilityTests {
        typealias Fixture = ModelFixture

        static let file = SpeechRecognitionRequest.transcription(.init())
        static let live = SpeechRecognitionRequest.transcription(
            .init(reportingOptions: [.volatileResults])
        )

        func makeModel(_ store: ModelAssetStore) -> ParakeetSpeechModel {
            ParakeetSpeechModel(manifest: Fixture.manifestWithLiveEncoder(), store: store)
        }

        /// Expects analysis to fail before preparation with the analyzer's error.
        func expectAnalysisFailsBeforePreparation(
            _ model: ParakeetSpeechModel,
            message: (String) -> Bool,
            sourceLocation: SourceLocation = #_sourceLocation
        ) async {
            let analyzer = SpeechAnalyzer(modules: [SpeechTranscriber(model: model)])
            let error = await #expect(throws: SpeechRecognitionError.self, sourceLocation: sourceLocation) {
                try await analyzer.prepareToAnalyze(in: nil)
            }
            #expect(error?.kind == .missingAssets, sourceLocation: sourceLocation)
            #expect(error.map { message($0.message) } == true, sourceLocation: sourceLocation)
            await analyzer.cancelAndFinishNow()
        }

        func notInstalledMessage(_ model: ParakeetSpeechModel) -> String {
            "Install assets for \(model.modelID) with AssetInventory before analysis."
        }

        @Test func partialInstallationIsUnavailable() async throws {
            try await withTemporaryModelRoot { root in
                let server = StubModelServer(files: Fixture.filesWithLiveEncoder)
                let store = server.makeStore(root: root)
                let model = makeModel(store)
                let (path, data) = try #require(Fixture.files.first)
                try await store.cache.storeData(
                    data,
                    repo: "Example/parakeet-test",
                    kind: .model,
                    revision: model.manifest.revision,
                    filename: path,
                    etag: Fixture.sha256(data)
                )
                #expect(await model.availability(for: Self.file) == .unavailable(.assetsNotInstalled))
                #expect(await model.assetStatus(for: Self.file) == .supported)
                await expectAnalysisFailsBeforePreparation(model) { $0 == notInstalledMessage(model) }
                #expect(server.requests.isEmpty)
            }
        }

        @Test func filesWithoutAVerificationMarkerAreUnavailable() async throws {
            try await withTemporaryModelRoot { root in
                let server = StubModelServer(files: Fixture.filesWithLiveEncoder)
                let store = server.makeStore(root: root)
                let model = makeModel(store)
                for (path, data) in Fixture.files {
                    try await store.cache.storeData(
                        data,
                        repo: "Example/parakeet-test",
                        kind: .model,
                        revision: model.manifest.revision,
                        filename: path,
                        etag: Fixture.sha256(data)
                    )
                }
                for path in Fixture.files.keys {
                    #expect(
                        FileManager.default.fileExists(
                            atPath: model.directory.appending(path: path).path
                        )
                    )
                }
                #expect(await model.availability(for: Self.file) == .unavailable(.assetsNotInstalled))
                await expectAnalysisFailsBeforePreparation(model) { $0 == notInstalledMessage(model) }
                #expect(server.requests.isEmpty)
            }
        }

        @Test func failedVerificationIsUnavailable() async throws {
            try await withTemporaryModelRoot { root in
                let server = StubModelServer(files: Fixture.filesWithLiveEncoder)
                let original = try #require(Fixture.files[Fixture.decoderProgram])
                server.setFile(Fixture.decoderProgram, Fixture.bytes(original.count, seed: 99))
                // One at a time, because the request of a cancelled download can reach the server late.
                let store = server.makeStore(root: root, maximumConcurrentDownloads: 1)
                let model = makeModel(store)
                let installation = try #require(
                    try await model.assetInstallationRequest(supporting: [Self.file])
                )
                let error = await #expect(throws: SpeechRecognitionError.self) {
                    try await installation.downloadAndInstall()
                }
                #expect(error?.kind == .assetVerificationFailed)
                #expect(await model.availability(for: Self.file) == .unavailable(.assetsNotInstalled))
                #expect(await model.assetStatus(for: Self.file) == .supported)
                let requests = server.requests.count
                await expectAnalysisFailsBeforePreparation(model) { $0 == notInstalledMessage(model) }
                #expect(server.requests.count == requests)
            }
        }

        @Test func installationInProgressIsUnavailable() async throws {
            try await withTemporaryModelRoot { root in
                let server = StubModelServer(files: Fixture.filesWithLiveEncoder)
                server.hold()
                let store = server.makeStore(root: root)
                let model = makeModel(store)
                let installation = try #require(
                    try await model.assetInstallationRequest(supporting: [Self.file])
                )
                let installing = Task {
                    // Wakes the waiter below if the installation ends without a held request.
                    defer { server.wakeHoldWaiters() }
                    try await installation.downloadAndInstall()
                }
                await server.waitForHeldRequest()
                guard store.isInstalling(model.manifest) else {
                    try await installing.value
                    Issue.record("The installation ended before the server held a request.")
                    return
                }

                #expect(await model.availability(for: Self.file) == .unavailable(.assetsInstalling))
                #expect(await model.assetStatus(for: Self.file) == .downloading)
                await expectAnalysisFailsBeforePreparation(model) {
                    $0.contains(model.modelID) && $0.contains("downloadAndInstall()")
                }

                server.release()
                try await installing.value
                #expect(await model.availability(for: Self.file) == .available)
            }
        }

        @Test func verifiedBaseStaysAvailableWhileAnotherRequestInstallsIt() async throws {
            try await withTemporaryModelRoot { root in
                let manifest = Fixture.manifestWithLiveEncoder()
                try await whileInstallingVerifiedPart(
                    manifest,
                    files: Fixture.filesWithLiveEncoder,
                    root: root
                ) { store in
                    let model = makeModel(store)
                    #expect(await model.availability(for: Self.file) == .available)
                    #expect(await model.availability(for: Self.live) == .available)
                    #expect(await model.assetStatus(for: Self.file) == .installed)
                }
            }
        }

        @Test func baseWithoutTheLiveEncoderIsAvailable() async throws {
            try await withTemporaryModelRoot { root in
                let server = StubModelServer(files: Fixture.filesWithLiveEncoder)
                let store = server.makeStore(root: root)
                let model = makeModel(store)
                try await store.install(model.manifest)

                #expect(await model.availability(for: Self.live) == .available)
                #expect(await model.assetStatus(for: Self.live) == .supported)
                #expect(await model.assetStatus(for: Self.file) == .installed)

                // Installing only the live encoder does not make the model unavailable.
                server.hold()
                let installing = Task {
                    // Wakes the waiter below if the installation ends without a held request.
                    defer { server.wakeHoldWaiters() }
                    try await store.install(model.manifest, parts: [.liveEncoder])
                }
                await server.waitForHeldRequest()
                guard store.isInstalling(model.manifest, part: .liveEncoder) else {
                    _ = try await installing.value
                    Issue.record("The installation ended before the server held a request.")
                    return
                }
                #expect(await model.availability(for: Self.live) == .available)
                #expect(await model.availability(for: Self.file) == .available)
                #expect(await model.assetStatus(for: Self.live) == .downloading)
                #expect(await model.assetStatus(for: Self.file) == .installed)
                server.release()
                _ = try await installing.value
                #expect(await model.assetStatus(for: Self.live) == .installed)
            }
        }

        @Test func stagedFileThatDisappearsAfterTheCheckIsMissing() async throws {
            let directory = URL.temporaryDirectory.appending(path: "anyspeech-staged-\(UUID())")
            defer { try? FileManager.default.removeItem(at: directory) }
            let model = ParakeetSpeechModel(assets: .directory(directory))
            let components = model.manifest.components
            for name in ["Encoder.mlmodelc", components.decoder, components.joint] {
                try FileManager.default.createDirectory(
                    at: directory.appending(path: name),
                    withIntermediateDirectories: true
                )
            }
            let vocabulary = directory.appending(path: components.vocabulary)
            try Data("[]".utf8).write(to: vocabulary)
            #expect(await model.availability(for: Self.file) == .available)

            try FileManager.default.removeItem(at: vocabulary)
            let format = try #require(
                AVAudioFormat(
                    commonFormat: .pcmFormatFloat32,
                    sampleRate: 16_000,
                    channels: 1,
                    interleaved: false
                )
            )
            let executor = model.makeExecutor()
            let error = await #expect(throws: SpeechRecognitionError.self) {
                try await executor.prepare(.init(request: Self.file, audioFormat: format))
            }
            #expect(error?.kind == .missingAssets)
            await executor.cancel()
        }
    }
#else
    @Test func parakeetRequiresAppleSilicon() async {
        let model = ParakeetSpeechModel()
        for request in [
            SpeechRecognitionRequest.transcription(.init()),
            .transcription(.init(reportingOptions: [.volatileResults])),
        ] {
            #expect(await model.availability(for: request) == .unavailable(.unsupportedHardware))
            #expect(await model.assetStatus(for: request) == .unsupported)
        }
    }
#endif
