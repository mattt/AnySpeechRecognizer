import AnySpeechRecognizer
import ArgumentParser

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
        let options = model
        let model = model.model()
        let request = SpeechRecognitionRequest.transcription(
            .init(reportingOptions: options.reportingOptions(results))
        )
        print(
            Self.describe(
                await model.availability(for: request),
                await model.assetStatus(for: request)
            )
        )
        if let diarizer = diarizer.diarizer(live: results.live) {
            print(
                Self.describe(
                    await diarizer.model.availability(for: .init()),
                    await diarizer.model.assetStatus(for: .init())
                )
            )
        }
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
