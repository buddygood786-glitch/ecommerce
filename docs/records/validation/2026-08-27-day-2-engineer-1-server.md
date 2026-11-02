# Day 2 Engineer 1 - Persistent local model server validation

Date: 2026-08-27

## Configuration

- Model: Qwen3-VL-2B-Instruct Q4_K_M
- Vision projector: Q8_0
- Runtime: llama.cpp build 10643, commit 192067b72
- Runtime build: Windows x86_64, Clang 20.1.8
- Execution: CPU only
- CPU threads: 4
- Context: 4,096 tokens
- Image minimum tokens: 1,024
- Host: 127.0.0.1
- Port: 8080
- Temperature: 0 for API tests

## Server verification

| Test | Result | Measurement / Notes |
| --- | --- | --- |
| llama-server executable | Pass | Build 10643, exit code 0 |
| Model loading | Pass | Qwen3-VL model loaded |
| Vision projector loading | Pass | Multimodal model loaded |
| Server startup | Pass | ~3.43 seconds to listening state |
| Server endpoint | Pass | http://127.0.0.1:8080 |
| Health check | Pass | HTTP 200, `{"status":"ok"}` |
| Server shutdown | Pass | Exited cleanly |
| Text inference | Pass | Response returned through `/completion` |
| Warm text request | Pass | 0.665 s |
| Second warm text request | Pass | 0.737 s |
| Image inference | Pass | Image request returned a model response |

## Output-quality observations

The server successfully performs text and image inference, but model output
still requires validation.

The one-word text test requested exactly `OK`, but the model returned:

`The user has asked for a single`

The image test returned a response containing unsupported attributes such as
`cotton` and `size: M`, and included extra text/JSON formatting.

These findings are consistent with the Day 1 model-quality results.

## Decision

**Persistent server infrastructure: Pass.**

The local Qwen3-VL model can remain loaded and accept subsequent requests
without restarting the model process.

**Automatic output publication: Not approved.**

Programmatic schema validation and human review remain required because the
model can invent unsupported product attributes and can violate strict output
format requirements.

## Raw-response requirement

Raw model responses from Day 2 tests must be preserved for validation rather
than silently cleaned or transformed before review.