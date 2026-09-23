# Engineering handoff - 2026-08-27 - Day 2 Engineer 1

## Completed

- Set up a persistent local llama.cpp server for Qwen3-VL-2B-Instruct.
- Added a PowerShell startup script at `scripts/start_local_server.ps1`.
- Configured the Qwen3-VL language model and vision projector.
- Configured CPU-only inference with 4 threads.
- Configured 4,096-token context.
- Configured minimum image tokens at 1,024.
- Bound the server to `127.0.0.1:8080`.
- Verified the server health endpoint.
- Verified text inference through the persistent server.
- Verified image inference through the persistent server.
- Preserved a raw image-model response for validation.

## Verification

- llama-server build: 10643
- llama.cpp commit: `192067b72`
- Runtime: Windows x86_64, Clang 20.1.8
- Server startup to listening state: approximately 3.43 seconds.
- Health endpoint: HTTP 200 with `{"status":"ok"}`.
- Warm text request 1: 0.665 seconds.
- Warm text request 2: 0.737 seconds.
- Image request: successful response returned.

## Current state

The persistent local model server is operational.

The model remains loaded between requests, avoiding the model reload cost of
the previous one-shot CLI workflow.

The multimodal configuration loads successfully without the previous
minimum-image-token warning.

Model output still requires validation. The image test produced unsupported
attributes and invalid/extra formatting. Raw responses must therefore be
preserved before validation or transformation.

## Raw validation artifact

- `docs/records/raw/2026-08-27-day-2-engineer-1/image-1533-raw-response.txt`

## Important limitations

- Do not automatically publish model-generated product attributes.
- Do not assume material, size, or other attributes are correct merely because
  the model returns them.
- Do not silently clean or replace raw model responses before validation.
- Programmatic schema validation and human review remain required.

## Files changed

- `scripts/start_local_server.ps1`
- `docs/records/validation/2026-08-27-day-2-engineer-1-server.md`
- `docs/records/handoffs/2026-08-27-day-2-engineer-1.md`
- `docs/records/raw/2026-08-27-day-2-engineer-1/image-1533-raw-response.txt`

## Next action

Hand the persistent local server and its usage details to the next engineer.
The next engineer can build or test the application-side integration against
`http://127.0.0.1:8080` while preserving the raw model responses.