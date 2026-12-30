import AnySpeechRecognizer
import ArgumentParser
import Foundation

struct Status: CancellableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Check hardware, locale, and local assets without downloading.",
        discussion: """
            Prints whether analysis can start and how complete the asset installation is. \
            With --live, the asset status includes the assets for volatile results. \
            With --diarize, also check the diarization model.
            """
    )

    @OptionGroup(title: "Model Options") var model: ModelOptions
    @OptionGroup var results: ResultOptions
    @OptionGroup(title: "Diarization Options") var diarizer: DiarizerOptions

    @concurrent func execute() async throws {
        for line in try await report() { try writeOutput(Data("\(line)\n".utf8)) }
    }

    /// Checks the requests that `transcribe` analyzes, then reports for each module
    /// whether analysis can start and how complete its asset installation is.
    /// - Throws: ``SpeechRecognitionError`` for a request that the model does not support,
    ///   as analysis would.
    func report() async throws -> [String] {
        let speechModel = model.model()
        let transcriber = model.transcriber(for: speechModel, results: results)
        let request = SpeechRecognitionRequest.transcription(transcriber.configuration)
        try request.validate(for: speechModel.capabilities)
        var lines = [
            Self.describe(
                await speechModel.availability(for: request),
                await speechModel.assetStatus(for: request)
            )
        ]
        if let diarizer = diarizer.diarizer(live: results.live) {
            let request = SpeakerDiarizationRequest(reportingOptions: diarizer.reportingOptions)
            try request.validate(for: diarizer.model.capabilities)
            lines.append(
                Self.describe(
                    await diarizer.model.availability(for: request),
                    await diarizer.model.assetStatus(for: request)
                )
            )
        }
        return lines
    }

    static func describe(
        _ availability: SpeechRecognitionAvailability,
        _ status: AssetInventory.Status
    ) -> String {
        let summary =
            switch availability {
            case .available: "available"
            case .unavailable(let reason): "unavailable (\(reason))"
            }
        return "\(summary); assets \(status)"
    }
}
