import CoreML
import Foundation
import Testing

@testable import AnySpeechRecognizer

struct TinyASRModelTests {
    func model(_ language: String, manifest: TinyASRModelManifest? = nil) -> TinyASRSpeechModel {
        TinyASRSpeechModel(
            language: .init(identifier: language),
            assets: .builtIn,
            manifest: manifest,
            store: .shared
        )
    }

    @Test(arguments: [
        ("en", "en-es-it-pt", "en"), ("en-US", "en-es-it-pt", "en"), ("pt-BR", "en-es-it-pt", "pt"),
        ("bn", "bn", "bn"), ("bn-IN", "bn", "bn"), ("fa-AF", "fa", "fa"), ("ru", "en-ru-uk", "ru"),
        ("uz", "uz", "uz-Latn"), ("uz-Latn", "uz", "uz-Latn"), ("uz-Cyrl", "uz", "uz-Cyrl"),
        ("zh", "zh", "zh-Hans"), ("zh-Hans", "zh", "zh-Hans"), ("zh-Hant", "zh", "zh-Hant"),
        ("zh-TW", "zh", "zh-Hant"), ("yue", "yue", "yue"), ("yue-HK", "yue", "yue"),
        ("zh-yue", "yue", "yue"), ("zh-yue-HK", "yue", "yue"), ("zh-HK", "zh", "zh-Hant"),
        ("zh-Hant-HK", "zh", "zh-Hant"), ("zh-Hans-HK", "zh", "zh-Hans"),
        ("ar", "ar", "ar"), ("ar-EG", "ar", "ar-EG"), ("arz", "ar", "ar-EG"),
        ("ar-LB", "ar", "ar-Levantine"), ("ar-SA", "ar", "ar-Gulf"), ("ar-IQ", "ar", "ar-IQ"),
        ("ar-MA", "ar", "ar-MA"), ("ar-SO", "ar", "ar"),
        ("ku", "ku", "ku-Kurmanji"), ("kmr", "ku", "ku-Kurmanji"), ("ku-Arab", "ku", "ku-Sorani"),
        ("ckb", "ku", "ku-Sorani"), ("ku-IQ", "ku", "ku-Sorani"),
        ("sr", "bg-sr-hr-bs-sl-mk", "sr"), ("sr-Latn", "bg-sr-hr-bs-sl-mk", "sr_latn"),
        ("no", "nl-sv-no-da-is-af", "no-Bokmål"), ("nb-NO", "nl-sv-no-da-is-af", "no-Bokmål"),
        ("nn", "nl-sv-no-da-is-af", "no-Nynorsk"),
        ("ja", "ja", "ja"), ("ja-Hira", "ja", "ja-Hira"), ("ja-Kana", "ja", "ja-Kana"),
        ("ur", "hi-mr-ur", "ur"), ("ur-Arab", "hi-mr-ur", "ur"), ("iw", "he", "he"),
    ])
    func findsThePackOfALanguage(language: String, pack: String, code: String) {
        let model = model(language)
        #expect(model.packLanguage == .init(pack: pack, code: code))
        #expect(model.pack == pack)
        #expect(model.modelID == "tinyasr-\(pack)")
    }

    /// A pack writes a language in one script, except for the variants that it names.
    @Test(arguments: ["", "sw", "tlh", "pa-PK", "az-Cyrl", "mn-Mong", "hi-Latn", "en-Dsrt", "uz-Arab"])
    func reportsUnsupportedLanguages(language: String) async {
        let model = model(language)
        #expect(model.pack == nil)
        let error = await #expect(throws: SpeechRecognitionError.self) {
            try await model.assetInstallationRequest(supporting: [.transcription(.init())])
        }
        #if arch(arm64)
            #expect(
                await model.availability(for: .transcription(.init()))
                    == .unavailable(.unsupportedLanguage)
            )
            #expect(error?.kind == .unsupportedLanguage)
        #endif
    }

    /// Every listed language finds a pack, and together they reach every code in the table.
    @Test func listsEveryLanguage() {
        let found = TinyASRSpeechModel.supportedLanguages.compactMap { TinyASRLanguage($0) }
        #expect(found.count == TinyASRSpeechModel.supportedLanguages.count)
        let table = TinyASRLanguage.packs.flatMap { entry in
            entry.codes.map { TinyASRLanguage(pack: entry.pack, code: $0) }
        }
        #expect(Set(found) == Set(table))
        #expect(found.count == table.count)
    }

    @Test func describesTheModel() async throws {
        let model = TinyASRSpeechModel(language: .init(identifier: "uz-Cyrl"))
        #expect(model.assets == .builtIn)
        #expect(model.encoderComputeUnits == .cpuAndGPU)
        #expect(model.attribution.contains("Apache License"))
        #expect(model.attribution.contains("Silero"))
        let diagnostics = await model.diagnostics()
        #expect(diagnostics.requestedLocale == "uz-Cyrl")
        #expect(diagnostics.effectiveLocale == "uz-Cyrl")
        #expect(diagnostics.modelRepository == "mattt/tinyasr-coreml")
        #expect(diagnostics.modelRevision == TinyASRModelManifest.builtIn["uz"]?.revision)
        // The locale selects the same language again, also when the pack has another code for it.
        for language in TinyASRSpeechModel.supportedLanguages {
            let model = TinyASRSpeechModel(language: language)
            let locale = try #require(await model.diagnostics().effectiveLocale)
            #expect(TinyASRLanguage(.init(identifier: locale)) == model.packLanguage)
        }
        #expect(diagnostics.computeConfiguration.hasPrefix("encoder cpuAndGPU;"))
        #expect(model.capabilities.languageControl)
        #expect(model.capabilities.liveInput)
        #expect(model.capabilities.transcription?.reportingOptions == [.volatileResults])
        #expect(model.capabilities.transcription?.attributeOptions == [.audioTimeRange])
    }

    // MARK: Assets

    static let files: [String: Data] = [
        "bn/AudioEncoder.mlmodelc/model.mil": ModelFixture.bytes(5_000, seed: 21),
        "bn/AudioEncoder.mlmodelc/weights/weight.bin": ModelFixture.bytes(64 * 1024, seed: 22),
        "bn/weights.safetensors": ModelFixture.bytes(9_000, seed: 23),
        "bn/tinyasr_config.json": Data("{}".utf8),
        "bn/LICENSE": Data("Apache License".utf8),
    ]

    static func manifest(_ files: [String: Data] = files) -> TinyASRModelManifest {
        .init(
            pack: "bn",
            revision: "0123456789abcdef0123456789abcdef01234567",
            files: files.keys.sorted().map { path in
                .init(
                    path: path,
                    size: Int64(files[path]!.count),
                    sha256: ModelFixture.sha256(files[path]!)
                )
            }
        )
    }

    @Test func manifestsHoldOnePack() throws {
        try Self.manifest().validate()
        for component in TinyASRModelManifest.components {
            let files = Self.files.filter { !$0.key.hasPrefix("bn/\(component)") }
            #expect(throws: SpeechRecognitionError.self) { try Self.manifest(files).validate() }
        }
        var files = Self.files
        files["en-es-it-pt/weights.safetensors"] = Data("x".utf8)
        #expect(throws: SpeechRecognitionError.self) { try Self.manifest(files).validate() }
    }

    /// The packs of the source. A pack that is not in the language table has only languages that
    /// another pack is used for; it can be pinned, but no language selects it.
    static let sourcePacks = Set(TinyASRLanguage.packs.map(\.pack)).union(["en-fa"])

    /// Every pack is pinned at one revision, with its license files, so each language installs.
    @Test func builtInManifestsAreValid() throws {
        #expect(Self.sourcePacks.count == 38)
        #expect(Set(TinyASRModelManifest.builtIn.keys) == Self.sourcePacks)
        #expect(Set(TinyASRModelManifest.builtIn.values.map(\.revision)).count == 1)
        for (pack, manifest) in TinyASRModelManifest.builtIn {
            try manifest.validate()
            #expect(manifest.pack == pack)
            let paths = Set(manifest.files.map(\.path))
            #expect(paths.isSuperset(of: ["\(pack)/LICENSE", "\(pack)/NOTICE"]))
        }
        for language in TinyASRSpeechModel.supportedLanguages {
            let model = TinyASRSpeechModel(language: language)
            #expect(model.manifest != nil)
            #expect(model.manifest?.pack == model.pack)
        }
        for language in ["en", "fa"] { #expect(model(language).pack != "en-fa") }
    }

    #if arch(arm64)
        /// A pack without a pinned conversion has no files to install.
        @Test func packsWithoutAManifestNeedAStagedDirectory() async {
            let model = model("bn")
            let request = SpeechRecognitionRequest.transcription(.init())
            #expect(await model.availability(for: request) == .unavailable(.assetsNotInstalled))
            let error = await #expect(throws: SpeechRecognitionError.self) {
                try await model.assetInstallationRequest(supporting: [request])
            }
            #expect(error?.kind == .missingAssets)
        }

        /// An installation downloads the files of the language's pack, and the model loads them from
        /// the pack's folder.
        @Test(.timeLimit(.minutes(1))) func installsOnePack() async throws {
            let manifest = Self.manifest()
            try await withTemporaryModelRoot { root in
                let server = StubModelServer(files: Self.files)
                let model = TinyASRSpeechModel(
                    language: .init(identifier: "bn"),
                    assets: .builtIn,
                    manifest: manifest,
                    store: server.makeStore(root: root)
                )
                let request = SpeechRecognitionRequest.transcription(.init())
                let installation = try #require(
                    try await model.assetInstallationRequest(supporting: [request])
                )
                try await installation.downloadAndInstall()
                #expect(await model.availability(for: request) == .available)
                let directory = try #require(model.directory)
                #expect(directory.lastPathComponent == "bn")
                for name in TinyASRModelManifest.components {
                    #expect(FileManager.default.fileExists(atPath: directory.appending(path: name).path))
                }
            }
        }

        @Test func readsAStagedDirectory() async throws {
            try await withTemporaryModelRoot { root in
                let model = TinyASRSpeechModel(
                    language: .init(identifier: "en"),
                    assets: .directory(root)
                )
                let request = SpeechRecognitionRequest.transcription(.init())
                #expect(await model.availability(for: request) == .unavailable(.assetsNotInstalled))
                // A staged directory is not installed, and the error names it.
                let missing = await #expect(throws: SpeechRecognitionError.self) {
                    try await model.assetInstallationRequest(supporting: [request])
                }
                #expect(missing?.kind == .missingAssets)
                #expect(missing?.localizedDescription.contains(root.lastPathComponent) == true)
                try Self.stage(TinyASRTestSupport.configuration, in: root)
                #expect(await model.availability(for: request) == .available)
                // The Neural Engine gives wrong output, so preparation fails with the same files.
                let neural = TinyASRSpeechModel(
                    language: .init(identifier: "en"),
                    assets: .directory(root),
                    encoderComputeUnits: .cpuAndNeuralEngine
                )
                #expect(await neural.availability(for: request) == .unavailable(.unsupportedHardware))
                // The pack in the directory must have the language.
                let french = TinyASRSpeechModel(
                    language: .init(identifier: "fr"),
                    assets: .directory(root)
                )
                let error = await #expect(throws: SpeechRecognitionError.self) {
                    try await french.makeExecutor().prepare(
                        .init(request: request, audioFormat: AudioFormats.monoFloat16k)
                    )
                }
                #expect(error?.kind == .unsupportedLanguage)
            }
        }
    #endif

    /// Writes valid files and a directory that is not a Core ML model.
    static func stage(_ configuration: TinyASRConfiguration, in directory: URL) throws {
        let encoder = directory.appending(path: CoreMLTinyASREncoder.modelName)
        try FileManager.default.createDirectory(at: encoder, withIntermediateDirectories: true)
        try Data().write(to: encoder.appending(path: "model.mil"))
        try JSONEncoder().encode(configuration).write(
            to: directory.appending(path: TinyASRModelFiles.configurationName)
        )
        try TinyASRTestSupport.weights().write(
            to: directory.appending(path: TinyASRModelFiles.weightsName)
        )
    }
}
