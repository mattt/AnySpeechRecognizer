import Foundation

@testable import AnySpeechRecognizer

/// Answers written by hand from the examples in Google's documentation,
/// read on 2026-12-26. None was recorded from the server.
enum GeminiFixtures {
    /// The example answer in "Parsing transcription output",
    /// https://ai.google.dev/gemini-api/docs/transcribe#parsing-output.
    static let words = #"""
        {
          "id": "interactions/abc123xyz",
          "status": "completed",
          "steps": [
            {
              "id": "step_001",
              "type": "model_output",
              "content": [
                {
                  "type": "text",
                  "text": "Hello world",
                  "annotations": [
                    {
                      "type": "word_info",
                      "text": "Hello",
                      "speaker": "spk:0",
                      "language_code": "en",
                      "start_offset": "0.100s",
                      "end_offset": "0.400s"
                    },
                    {
                      "type": "word_info",
                      "text": "world",
                      "speaker": "spk:0",
                      "language_code": "en",
                      "start_offset": "0.500s",
                      "end_offset": "0.800s"
                    }
                  ]
                }
              ]
            }
          ]
        }
        """#

    /// An answer without word times, whose annotation spans the segment
    /// and has no offsets, as the same section describes.
    static func segment(_ text: String) -> String {
        #"""
        {"id": "interactions/abc123xyz", "status": "completed", "steps": [
          {"id": "step_001", "type": "model_output", "content": [
            {"type": "text", "text": "\#(text)", "annotations": [
              {"type": "word_info", "text": "\#(text)", "language_code": "en"}
            ]}
          ]}
        ]}
        """#
    }

    /// An error body of the shape in https://ai.google.dev/gemini-api/docs/api-errors.
    static func error(code: String, message: String) -> String {
        #"{"error": {"code": "\#(code)", "message": "\#(message)"}}"#
    }
}
