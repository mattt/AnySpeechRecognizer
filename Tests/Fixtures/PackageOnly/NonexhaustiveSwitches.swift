import AnySpeechRecognizer
import Foundation

// Each enum is `@nonexhaustive`, so a `switch` outside the package needs `@unknown default`.
// Tools/check-compatibility.sh checks that a `switch` without it fails to compile.

func name(of state: SpeechAnalyzer.State) -> String {
    switch state {
    case .configured: "configured"
    case .preparing: "preparing"
    case .analyzing: "analyzing"
    case .draining: "draining"
    case .finished: "finished"
    case .failed: "failed"
    case .cancelled: "cancelled"
    @unknown default: "unknown"
    }
}

func name(of option: SpeakerDiarizer.ReportingOption) -> String {
    switch option {
    case .volatileResults: "volatileResults"
    @unknown default: "unknown"
    }
}

func name(of request: SpeechRecognitionRequest) -> String {
    switch request {
    case .transcription: "transcription"
    case .dictation: "dictation"
    @unknown default: "unknown"
    }
}

func name(of reason: SpeechRecognitionAvailability.UnavailableReason) -> String {
    switch reason {
    case .assetsNotInstalled: "assetsNotInstalled"
    case .assetsInstalling: "assetsInstalling"
    case .unsupportedHardware: "unsupportedHardware"
    case .unsupportedLanguage: "unsupportedLanguage"
    @unknown default: "unknown"
    }
}

func name(of status: AssetInventory.Status) -> String {
    switch status {
    case .unsupported: "unsupported"
    case .downloading: "downloading"
    case .supported: "supported"
    case .installed: "installed"
    @unknown default: "unknown"
    }
}

func name(of assets: ParakeetSpeechModel.Assets) -> String {
    switch assets {
    case .builtIn: "builtIn"
    case .directory(let url): url.path
    @unknown default: "unknown"
    }
}

func name(of assets: QwenSpeechModel.Assets) -> String {
    switch assets {
    case .builtIn: "builtIn"
    case .directory(let url): url.path
    @unknown default: "unknown"
    }
}

func name(of assets: CohereSpeechModel.Assets) -> String {
    switch assets {
    case .builtIn: "builtIn"
    case .directory(let url): url.path
    @unknown default: "unknown"
    }
}

func name(of assets: TinyASRSpeechModel.Assets) -> String {
    switch assets {
    case .builtIn: "builtIn"
    case .directory(let url): url.path
    @unknown default: "unknown"
    }
}

func name(of assets: SortformerDiarizationModel.Assets) -> String {
    switch assets {
    case .builtIn: "builtIn"
    case .compiledModel(let url): url.path
    @unknown default: "unknown"
    }
}

// SpeechRecognitionAvailability stays exhaustive, so a `switch` needs no `@unknown default`.
func name(of availability: SpeechRecognitionAvailability) -> String {
    switch availability {
    case .available: "available"
    case .unavailable(let reason): name(of: reason)
    }
}

@main enum NonexhaustiveSwitchesExample {
    static func main() {
        print(name(of: SpeechAnalyzer.State.configured))
        print(name(of: SpeakerDiarizer.ReportingOption.volatileResults))
        print(name(of: SpeechRecognitionRequest.transcription(.init())))
        print(name(of: SpeechRecognitionAvailability.unavailable(.assetsNotInstalled)))
        print(name(of: AssetInventory.Status.installed))
        print(name(of: ParakeetSpeechModel.Assets.builtIn))
        print(name(of: QwenSpeechModel.Assets.builtIn))
        print(name(of: CohereSpeechModel.Assets.builtIn))
        print(name(of: TinyASRSpeechModel.Assets.builtIn))
        print(name(of: SortformerDiarizationModel.Assets.builtIn))
    }
}
