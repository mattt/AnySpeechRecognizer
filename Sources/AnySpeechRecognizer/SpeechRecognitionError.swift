import Foundation

/// An error in configuration, audio, session control, or a recognition backend.
/// Task cancellation uses `CancellationError` instead.
///
/// Every error has a ``kind`` that names what went wrong
/// and a ``message`` that describes it.
/// ``underlyingError`` has the error that caused this one, if any.
///
/// Match an error by its kind:
///
/// ```swift
/// do {
///     try await analyzer.prepareToAnalyze(in: nil)
/// } catch let error as SpeechRecognitionError where error.kind == .missingAssets {
///     print("Install the assets first: \(error.message)")
/// }
/// ```
///
/// ## Migration from version 0.3
///
/// Through version 0.3, `SpeechRecognitionError` is an enum,
/// and version 0.4 makes it a struct.
/// Code that creates an error compiles unchanged,
/// because each case of the enum is now a static factory or property with the same message.
/// Code that matches a case needs these changes:
///
/// - Replace `catch SpeechRecognitionError.missingAssets(let message)`
///   and the same pattern for the other cases
///   with `catch let error as SpeechRecognitionError where error.kind == .missingAssets`,
///   and read ``message``.
/// - Replace `catch SpeechRecognitionError.backendFailure(let underlying)`
///   with a comparison of ``kind`` to ``Kind/backendFailure``,
///   and read ``underlyingError``.
/// - Replace `switch error` over the cases with `switch error.kind`,
///   and add a `default` case.
///
/// Two results change without a compiler error:
///
/// - An error prints as its ``message``, without the name of the case.
/// - An `NSError` made from an error has the same code for every kind.
///   Read ``kind`` instead.
///
/// - Note: This API is exclusive to AnySpeechRecognizer
///   and using it means your code is no longer drop-in compatible
///   with the Speech framework.
public struct SpeechRecognitionError: Error, Sendable, CustomStringConvertible, LocalizedError {
    /// What went wrong. More kinds can be added, so a `switch` over them needs a `default`.
    public struct Kind: Hashable, Sendable, CustomStringConvertible {
        public let description: String

        private init(_ description: String) {
            self.description = description
        }

        /// The provider does not support a requested module, option, or operation.
        public static let unsupportedConfiguration = Kind("Unsupported configuration")
        /// The selected backend cannot run on this device.
        public static let unavailableProvider = Kind("Unavailable provider")
        /// The backend cannot recognize the requested locale.
        public static let unsupportedLanguage = Kind("Unsupported language")
        /// Required assets are absent.
        public static let missingAssets = Kind("Missing assets")
        /// A downloaded model file does not match its expected size or digest.
        public static let assetVerificationFailed = Kind("Asset verification failed")
        /// The audio format, duration, or sample data is invalid.
        public static let invalidAudio = Kind("Invalid audio")
        /// An operation conflicts with the current session state.
        public static let invalidSessionState = Kind("Invalid session state")
        /// The consumer did not drain the finite result buffer.
        public static let bufferOverflow = Kind("Buffer overflow")
        /// A backend returned inconsistent text or timing.
        public static let invalidResult = Kind("Invalid result")
        /// An upstream operation failed.
        public static let backendFailure = Kind("Backend failure")
    }

    /// What went wrong.
    public let kind: Kind

    /// A description of the error.
    public let message: String

    /// The error that caused this one, such as a backend's.
    public let underlyingError: (any Error)?

    /// Creates a speech recognition error.
    ///
    /// Prefer the static factories, such as ``missingAssets(_:)``,
    /// for the errors that they cover.
    ///
    /// - Parameters:
    ///   - kind: What went wrong.
    ///   - message: A description of the error.
    ///     If `nil`, the description is made from the kind and the underlying error.
    ///   - underlyingError: The error that caused this one.
    public init(
        kind: Kind,
        message: String? = nil,
        underlyingError: (any Error)? = nil
    ) {
        self.kind = kind
        self.message =
            message
            ?? underlyingError.map { "\(kind): \($0)" }
            ?? kind.description
        self.underlyingError = underlyingError
    }

    public var description: String { message }

    public var errorDescription: String? { message }
}

extension SpeechRecognitionError {
    /// The selected provider does not support a requested module, option, or operation.
    /// - Parameter message: A description of the error.
    public static func unsupportedConfiguration(_ message: String) -> SpeechRecognitionError {
        SpeechRecognitionError(kind: .unsupportedConfiguration, message: message)
    }

    /// The selected backend cannot run on this device.
    /// - Parameter message: A description of the error.
    public static func unavailableProvider(_ message: String) -> SpeechRecognitionError {
        SpeechRecognitionError(kind: .unavailableProvider, message: message)
    }

    /// The backend cannot recognize the requested locale.
    /// - Parameter message: A description of the error.
    public static func unsupportedLanguage(_ message: String) -> SpeechRecognitionError {
        SpeechRecognitionError(kind: .unsupportedLanguage, message: message)
    }

    /// Required assets are absent; install them before analysis.
    /// - Parameter message: A description of the error.
    public static func missingAssets(_ message: String) -> SpeechRecognitionError {
        SpeechRecognitionError(kind: .missingAssets, message: message)
    }

    /// A downloaded model file does not match its expected size or digest.
    /// - Parameter message: A description of the error that names the file.
    public static func assetVerificationFailed(_ message: String) -> SpeechRecognitionError {
        SpeechRecognitionError(kind: .assetVerificationFailed, message: message)
    }

    /// The audio format, duration, or sample data is invalid.
    /// - Parameter message: A description of the error.
    public static func invalidAudio(_ message: String) -> SpeechRecognitionError {
        SpeechRecognitionError(kind: .invalidAudio, message: message)
    }

    /// An operation conflicts with the current session state.
    /// - Parameter message: A description of the error.
    public static func invalidSessionState(_ message: String) -> SpeechRecognitionError {
        SpeechRecognitionError(kind: .invalidSessionState, message: message)
    }

    /// The consumer did not drain the finite result buffer.
    public static let bufferOverflow = SpeechRecognitionError(
        kind: .bufferOverflow,
        message: "The result buffer is full. Consume results during analysis, or cancel the analyzer."
    )

    /// A backend returned inconsistent text or timing.
    /// - Parameter message: A description of the error.
    public static func invalidResult(_ message: String) -> SpeechRecognitionError {
        SpeechRecognitionError(kind: .invalidResult, message: message)
    }

    /// An upstream operation failed.
    /// - Parameter underlying: The operation's error, which ``underlyingError`` returns.
    public static func backendFailure(underlying: any Error) -> SpeechRecognitionError {
        SpeechRecognitionError(
            kind: .backendFailure,
            message: "Speech recognition failed: \(underlying.localizedDescription)",
            underlyingError: underlying
        )
    }
}

func recognitionError(_ error: any Error) -> any Error {
    if error is CancellationError || error is SpeechRecognitionError { return error }
    if let error = error as? ModelAssetError, case .verificationFailed = error {
        return SpeechRecognitionError.assetVerificationFailed(error.localizedDescription)
    }
    return SpeechRecognitionError.backendFailure(underlying: error)
}
