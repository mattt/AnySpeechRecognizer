import Foundation
import Testing

@testable import AnySpeechRecognizer

/// Tests of an API key with whitespace around it, such as one that a file or a shell adds.
/// They use a real server, because URLSession changes or drops such a header field.
@Suite(.timeLimit(.minutes(1)))
struct HostedKeyTests {
    static let key = "spaced-test-key"

    /// The server gets the key without the whitespace, and an error does not show it.
    @Test(
        arguments: HostedModel.allCases,
        [" \(key)", "\(key) ", "\(key)\n", "\(key)\r\n", "\t\n \(key) \n"]
    )
    func removesWhitespaceAroundTheKey(model: HostedModel, spaced: String) async throws {
        let server = try await LoopbackServer { _ in
            var response = LoopbackServer.Response.json(
                #"{"error": {"message": "Rejected \#(Self.key).", "code": "\#(Self.key)"}}"#
            )
            response.status = 401
            response.headers["X-Rejected"] = Self.key
            return response
        }
        let session = URLSession(configuration: .ephemeral)
        defer { session.invalidateAndCancel() }
        let client = try model.client(server.origin, key: spaced, session: session)
        let error = await #expect(throws: (any Error).self) {
            try await client.transcribeOneSecond()
        }
        #expect(server.requests.map { $0.headers[model.keyHeader] } == [model.keyValue(Self.key)])
        let failure: (message: String?, code: String?, headers: [String: String], body: Data?)? =
            switch error {
            case let error as OpenAISpeechModelError:
                (error.message, error.code, error.headerFields, error.body)
            case let error as GeminiSpeechModelError:
                (error.message, error.code, error.headerFields, error.body)
            default: nil
            }
        #expect(failure?.message == "Rejected [redacted].")
        #expect(failure?.code == "[redacted]")
        #expect(failure?.headers["X-Rejected"] == "[redacted]")
        let body = try #require(failure?.body)
        #expect(!String(decoding: body, as: UTF8.self).contains(Self.key))
    }

    /// A key of whitespace only is like an empty key: the request has no field for it.
    @Test(arguments: HostedModel.allCases, ["", " ", "\n", " \r\n\t"])
    func sendsNoFieldForAKeyOfWhitespace(model: HostedModel, key: String) async throws {
        let server = try await LoopbackServer { _ in .json(model.answer("One two.")) }
        let session = URLSession(configuration: .ephemeral)
        defer { session.invalidateAndCancel() }
        let client = try model.client(server.origin, key: key, session: session)
        #expect(try await client.transcribeOneSecond().text == "One two.")
        #expect(server.requests.count == 1)
        #expect(server.requests.first?.headers[model.keyHeader] == nil)
    }
}
