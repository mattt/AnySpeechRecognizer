#!/usr/bin/env bash
# Runs the opt-in recognition tests whose inputs are set in the environment.
# Apple:    ANYSPEECH_INTEGRATION_AUDIO=<speech file>
# Parakeet: ANYSPEECH_PARAKEET_MODELS=<staged model directory>
#           ANYSPEECH_PARAKEET_LONG_AUDIO=<speech longer than 15 s>
#           ANYSPEECH_PARAKEET_SHORT_AUDIO=<speech shorter than 15 s> (optional)
# Qwen:     ANYSPEECH_QWEN_MODELS=<directory from Tools/QwenConversion/convert.py>
#           ANYSPEECH_QWEN_AUDIO=<speech file>
# Cohere:   ANYSPEECH_COHERE_MODELS=<directory from Tools/CohereConversion/convert.py>
#           ANYSPEECH_COHERE_AUDIO=<speech file>
# TinyASR:  ANYSPEECH_TINYASR_MODELS=<directory from Tools/TinyASRConversion/convert.py>
#           ANYSPEECH_TINYASR_AUDIO=<speech file>
#           ANYSPEECH_TINYASR_LANGUAGE=<language of the file> (optional; default: en)
# OpenAI:   ANYSPEECH_OPENAI_BASE_URL=<base URL of an OpenAI-compatible API>
#           ANYSPEECH_OPENAI_MODEL=<model ID>
#           ANYSPEECH_OPENAI_AUDIO=<speech file>
#           ANYSPEECH_OPENAI_WORD_TIMES=1 (optional; the model returns word times)
#           OPENAI_API_KEY=<key> (optional; sent when set)
#           Set all three of the first settings or none. These tests send the audio to the server.
set -euo pipefail

cd "$(dirname "$0")/.."
filters=()
if [ -n "${ANYSPEECH_INTEGRATION_AUDIO:-}" ]; then
    filters+=(--filter AppleIntegration)
fi
if [ -n "${ANYSPEECH_PARAKEET_MODELS:-}" ]; then
    filters+=(--filter ParakeetAnalyzer --filter ParakeetModelTests)
fi
if [ -n "${ANYSPEECH_QWEN_MODELS:-}" ]; then
    filters+=(--filter QwenAnalyzer)
fi
if [ -n "${ANYSPEECH_COHERE_MODELS:-}" ]; then
    filters+=(--filter CohereAnalyzer)
fi
if [ -n "${ANYSPEECH_TINYASR_MODELS:-}${ANYSPEECH_TINYASR_AUDIO:-}" ]; then
    if [ -z "${ANYSPEECH_TINYASR_MODELS:-}" ] || [ -z "${ANYSPEECH_TINYASR_AUDIO:-}" ]; then
        echo "error: Set ANYSPEECH_TINYASR_MODELS and ANYSPEECH_TINYASR_AUDIO together." >&2
        exit 1
    fi
    filters+=(--filter TinyASRAnalyzer)
fi
openai_settings=0
for setting in ANYSPEECH_OPENAI_BASE_URL ANYSPEECH_OPENAI_MODEL ANYSPEECH_OPENAI_AUDIO; do
    if [ -n "${!setting:-}" ]; then
        openai_settings=$((openai_settings + 1))
    fi
done
if [ "$openai_settings" -ne 0 ] && [ "$openai_settings" -ne 3 ]; then
    echo "error: Set ANYSPEECH_OPENAI_BASE_URL, ANYSPEECH_OPENAI_MODEL," \
        "and ANYSPEECH_OPENAI_AUDIO together." >&2
    exit 1
fi
if [ "$openai_settings" -eq 3 ]; then
    filters+=(--filter OpenAIAnalyzer --filter OpenAIIntegrationSettings)
fi
if [ "${#filters[@]}" -eq 0 ]; then
    echo "error: Set ANYSPEECH_INTEGRATION_AUDIO, ANYSPEECH_PARAKEET_MODELS," \
        "ANYSPEECH_QWEN_MODELS, ANYSPEECH_COHERE_MODELS, ANYSPEECH_TINYASR_MODELS," \
        "or ANYSPEECH_OPENAI_BASE_URL." >&2
    exit 1
fi
exec xcrun swift test --no-parallel "${filters[@]}"
