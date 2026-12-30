# ``AnySpeechRecognizer``

Analyze speech with Apple's modern Speech API and a choice of recognition engine.

## Overview

AnySpeechRecognizer implements ``SpeechAnalyzer-15uy6``, ``SpeechTranscriber-4hzdf``,
``DictationTranscriber-718h6``, ``SpeechDetector-88d0e``, and ``AssetInventory-enum``
with the same call shape as Apple's Speech framework.
Create a ``SpeechTranscriber-4hzdf`` with a locale for Apple Speech,
or with a ``SpeechRecognitionModel`` such as ``ParakeetSpeechModel``.
The models that run on Core ML take Core ML's `MLComputeUnits`,
which the package re-exports, so setting compute units needs no `import CoreML`.
``OpenAISpeechModel`` sends audio to a server with OpenAI's transcription API,
and ``GeminiSpeechModel`` sends it to Google's Gemini API.
Use ``AssetInventory-enum`` to install assets explicitly;
analysis never downloads.
A model's ``SpeechRecognitionModel/availability(for:)`` reports whether analysis of a request
can start: ``SpeechRecognitionAvailability/available``,
or ``SpeechRecognitionAvailability/unavailable(_:)`` with a reason.
For a request that a model reports as unavailable,
preparation throws a ``SpeechRecognitionError`` before the model loads anything.
Apple-backed modules run on Apple's native analyzer instead,
so for a locale that Speech does not support,
preparation fails with Apple's error, such as `SFSpeechError`.
Consume each module's results while ``SpeechAnalyzer-15uy6`` reads a file or live input,
then finalize the analyzer to close result delivery.

``SpeakerDiarizer``, which is exclusive to AnySpeechRecognizer,
identifies speakers on the same timeline as a transcriber.

For a module whose model is not ``SystemSpeechModel``,
the analyzer checks the module's ``SpeechRecognitionRequest``
against the provider's declared capabilities.
A request for a module or an option that the capabilities exclude fails
with an error of the kind `unsupportedConfiguration`.
The ``AnalysisContext-typealias`` is a separate input, which each model applies or ignores:
a model whose ``SpeechRecognitionCapabilities/contextualStrings`` is `false`
ignores the context's contextual strings without an error.
If the module is not prepared when an input operation starts
and it requests an option that the capabilities exclude,
the operation fails before it reads input, also when the input is empty.
Preparation checks the request again before the executor's `prepare(_:)`.
An unavailable model, missing required assets, and other configuration that a provider rejects
in its own preparation, such as an out-of-range value, fail when the analyzer prepares the module.
If you do not call ``SpeechAnalyzer-15uy6/prepareToAnalyze(in:)``,
the session's first preparation happens at its first buffer.
An input operation that reads no audio starts no preparation.
If no preparation has started when it ends, the analyzer still asks the module's model
whether it is available, and an unavailable model fails the operation and the session.
Callers who need these errors before any input can call
``SpeechAnalyzer-15uy6/prepareToAnalyze(in:)`` first.
After that, ``SpeechAnalyzer-15uy6/setModules(_:)`` prepares an added module
during the change.
If input or result consumption stops early, call
``SpeechAnalyzer-15uy6/cancelAndFinishNow()`` and wait for cleanup.

## Topics

### Essentials

- <doc:MigratingFromSpeech>
- <doc:MigratingToVersion0.4>

### Analysis

- ``SpeechAnalyzer-15uy6``
- ``SpeechTranscriber-4hzdf``
- ``DictationTranscriber-718h6``
- ``SpeechDetector-88d0e``
- ``SpeechModule-4fedk``
- ``LocaleDependentSpeechModule-9i7ay``
- ``SpeechModuleResult-3q1a7``
- ``SpeechModuleResults``
- ``SpeechModels-2mxog``
- ``AnalyzerInput-typealias``
- ``AnalysisContext-typealias``

### Models

- ``SystemSpeechModel``
- ``ParakeetSpeechModel``
- ``QwenSpeechModel``
- ``CohereSpeechModel``
- ``TinyASRSpeechModel``
- ``OpenAISpeechModel``
- ``OpenAISpeechModelError``
- ``GeminiSpeechModel``
- ``GeminiSpeechModelError``

### Custom providers

- ``SpeechRecognitionModel``
- ``SpeechRecognitionExecutor``
- ``SpeechRecognitionPreparation``
- ``SpeechRecognitionCapabilities``
- ``SpeechRecognitionConfiguration``
- ``DictationRecognitionConfiguration``
- ``SpeechRecognitionRequest``
- ``SpeechRecognitionResult``
- ``SpeechRecognitionResultSink``
- ``SpeechAnalysisInput``
- ``TimedAudioBuffer``

### Speaker diarization

- ``SpeakerDiarizer``
- ``SortformerDiarizationModel``
- ``SpeakerDiarizationModel``
- ``SpeakerDiarizationExecutor``
- ``SpeakerDiarizationPreparation``
- ``SpeakerDiarizationCapabilities``
- ``SpeakerDiarizationRequest``
- ``SpeakerDiarizationResultSink``
- ``SpeakerTimeline``
- ``SpeakerTurn``
- ``Foundation/AttributeScopes/AnySpeechRecognizerAttributes``
- ``Foundation/AttributeScopes/anySpeechRecognizer``
- ``Foundation/AttributeDynamicLookup/subscript(dynamicMember:)-ht92``
- ``Foundation/AttributedString/speakerTurns``

### Preparation and diagnosis

- ``AssetInventory-enum``
- ``AssetInstallationRequest-6zjus``
- ``SpeechRecognitionAvailability``
- ``SpeechRecognitionDiagnostics``
- ``SpeechRecognitionError``
