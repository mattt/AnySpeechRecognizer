import Foundation

/// The pinned files of the published conversion of one TinyASR pack and the facts needed to verify
/// and credit them.
///
/// All packs are in one repository, which has a folder for each pack, so an installation downloads
/// only the folder of its pack.
/// The built-in manifests are Swift literals that `Tools/make-tinyasr-manifest.py` generates.
struct TinyASRModelManifest: PinnedModelManifest, Hashable {
    typealias File = ParakeetModelManifest.File
    typealias Part = ParakeetModelManifest.Part

    /// The name of the pack, such as `en-es-it-pt`, which is also its folder in the repository.
    let pack: String
    let revision: String
    /// The files of the pack, whose paths start with the pack's folder.
    let files: [File]

    var identifier: String { "tinyasr-\(pack)" }
    var repository: String { "mattt/tinyasr-coreml" }
    var contractVersion: Int { TinyASRConfiguration.supportedContractVersion }

    /// The files and the compiled model directory that the runtime loads from a pack's folder.
    static let components = [
        CoreMLTinyASREncoder.modelName, TinyASRModelFiles.weightsName,
        TinyASRModelFiles.configurationName,
    ]

    /// A single base part: every file is required.
    var parts: [Part] { [.base] }

    func files(in part: Part) -> [File] { part == .base ? files : [] }

    func validate() throws {
        try ParakeetModelManifest.validatePinnedFiles(
            identifier: identifier,
            repository: repository,
            revision: revision,
            files: files,
            components: Self.components.map { "\(pack)/\($0)" }
        )
        guard files.allSatisfy({ $0.path.hasPrefix("\(pack)/") }) else {
            throw SpeechRecognitionError.unsupportedConfiguration(
                "The \(identifier) manifest is invalid: a file is not in the pack's folder."
            )
        }
    }
}

/// The configuration and the weights of a converted pack, which the runtime reads before the encoder.
struct TinyASRModelFiles {
    static let weightsName = "weights.safetensors"
    static let configurationName = "tinyasr_config.json"

    let configuration: TinyASRConfiguration
    let weights: TinyASRWeights

    init(directory: URL) throws {
        func url(_ name: String) throws -> URL {
            let url = directory.appending(path: name)
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw SpeechRecognitionError.missingAssets("Missing TinyASR file \(url.path).")
            }
            return url
        }
        do {
            let data = try Data(
                contentsOf: url(Self.configurationName),
                options: .mappedIfSafe
            )
            guard data.count <= TinyASRConfiguration.maximumFileSize else {
                throw SpeechRecognitionError.missingAssets(
                    "The TinyASR configuration in \(directory.path) is too large."
                )
            }
            configuration = try JSONDecoder().decode(TinyASRConfiguration.self, from: data)
            try configuration.validate()
            try Task.checkCancellation()
            weights = try TinyASRWeights(contentsOf: url(Self.weightsName))
        } catch let error where error is SpeechRecognitionError || error is CancellationError {
            throw error
        } catch {
            throw SpeechRecognitionError.missingAssets(
                "The TinyASR files in \(directory.path) are not valid: \(error.localizedDescription)"
            )
        }
    }
}
