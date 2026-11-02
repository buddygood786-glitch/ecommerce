> Historical document. For the implementation as of 2026-09-10, see [CURRENT_STATUS.md](CURRENT_STATUS.md) and the [root README](../README.md). Model deployment claims below must not be assumed to describe this checkout.

# Ecommerce AI Project — Current Status and Four-Day Plan

Date: 2026-08-25

## 1. Current project status

### Objective

Build a lightweight local AI component for ecommerce tasks such as product-image
analysis, product descriptions, categorization, search tags, structured product
attributes, and customer-facing answers.

### Completed

- Selected **Qwen3-VL-2B-Instruct** as the lightweight local model.
- Installed the official language checkpoint in **GGUF Q4_K_M** format.
- Installed the matching **Q8 vision projector** for image input.
- Installed a local Windows CPU build of **llama.cpp**.
- Replaced the previous Transformers/BitsAndBytes test implementation with a
  llama.cpp-based test runner.
- Added an ecommerce-focused system prompt that tells the model not to invent
  product attributes.
- Added support for:
  - Text prompts
  - Optional product images
  - Configurable maximum output length
  - JSON-oriented instructions
- Removed the obsolete Qwen2.5-VL-7B checkpoint.
- Removed the redundant llama.cpp download archive.
- Reorganized the workspace into clear model, runtime, test, and documentation
  directories.

### Verified results

| Check | Result |
| --- | --- |
| Model file present | Pass |
| llama.cpp runtime present | Pass |
| Model load on CPU | Pass |
| Basic text generation | Pass |
| Expected smoke-test response (`OK`) | Pass |
| Clean process exit | Pass |
| Cold smoke-test duration | 10.4 seconds |
| Prompt processing speed | 43.1 tokens/second |
| Product-image quality test | Pending |
| Ecommerce JSON quality test | Pending |
| Application integration | Pending |

The earlier 7B model did not complete useful local inference reliably. The new
2B model completes the smoke test and is substantially more appropriate for the
available laptop hardware.

### Current workspace layout

```text
ecommerce/
├── docs/
│   ├── MODEL_VALIDATION.md
│   └── PROJECT_STATUS_AND_4_DAY_PLAN.md
├── models/
│   └── qwen3-vl-2b/
│       ├── Qwen3VL-2B-Instruct-Q4_K_M.gguf
│       └── mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf
├── runtime/
│   └── llama.cpp/
├── tests/
│   ├── test_chat.py
│   └── test_load.py
└── README.md
```

### Important limitations

- Only the basic text smoke test has passed.
- Product-image understanding has not yet been tested with representative
  ecommerce images.
- Description, category, tag, and JSON accuracy have not yet been scored.
- The model currently runs as a command-line test, not a persistent service.
- No ecommerce backend or user interface is currently present in this
  workspace.
- The model reloads for each command, which adds avoidable latency.
- The model must not be allowed to publish generated product facts without
  validation or human review.

## 2. Team schedule and working method

- Duration: **4 days**
- Engineers: **2**
- Time per engineer: **2 hours per day**
- Total engineering time: **16 hours**
- Work is sequential:
  1. Engineer 1 works for two hours.
  2. Engineer 1 records a handoff.
  3. Engineer 2 reviews the handoff and continues for two hours.

Each engineer should reserve the final 10 minutes of the session for testing and
handoff notes.

## 3. Four-day implementation plan

### Day 1 — Model suitability validation

#### Engineer 1 — Text and structured-output evaluation

Time: 2 hours

Tasks:

1. Confirm the installation test and default chat smoke test run successfully.
2. Create reusable prompts for:
   - Product-title generation
   - Short product descriptions
   - Detailed product descriptions
   - Category selection
   - Search-tag generation
   - Customer-support answers
3. Test at least two examples for every task.
4. Test strict JSON output for product attributes.
5. Record response time, correctness, JSON validity, and invented information.
6. Save prompts and expected results under `tests/prompts/`.
7. Update `docs/MODEL_VALIDATION.md`.

Deliverable:

- A repeatable text-evaluation set with documented results.

#### Engineer 2 — Product-image evaluation

Time: 2 hours

Tasks:

1. Select 5–10 representative product images.
2. Include at least one difficult example, such as a low-resolution image,
   unclear label, or multiple products.
3. Evaluate:
   - Product identification
   - Visible text extraction
   - Color recognition
   - Material recognition when visually supportable
   - Category selection
   - Structured attribute extraction
4. Mark every unsupported or invented attribute.
5. Record response and image-processing latency.
6. Update `docs/MODEL_VALIDATION.md` with pass/fail results.

Deliverable:

- A documented decision on whether the model is suitable for the initial
  ecommerce use cases.

#### Day 1 completion criteria

- Text and product-image evaluations have been executed.
- Known model limitations are documented.
- The team has a clear go/no-go decision for using Qwen3-VL-2B.

### Day 2 — Persistent inference service

#### Engineer 1 — Local model server

Time: 2 hours

Tasks:

1. Add a script that starts `llama-server.exe` with the selected model.
2. Configure:
   - Localhost-only binding
   - 4096-token context
   - CPU execution
   - Conservative thread count
   - Matching vision projector
3. Add a health-check command or script.
4. Confirm the model stays loaded between requests.
5. Measure server startup, first-request, and warm-request latency.
6. Document the server command and configuration.

Deliverable:

- A persistent local OpenAI-compatible inference endpoint.

#### Engineer 2 — Application client layer

Time: 2 hours

Tasks:

1. Create an application module such as:

   ```text
   src/
   └── ai/
       ├── client.py
       ├── prompts.py
       └── schemas.py
   ```

2. Implement initial functions:
   - `generate_product_description`
   - `extract_product_attributes`
   - `categorize_product`
   - `generate_search_tags`
   - `answer_customer_question`
3. Add request timeouts and readable connection errors.
4. Confirm multiple sequential requests do not reload the model.
5. Test one text request and one image request through the client.

Deliverable:

- A reusable Python client that calls the persistent local model server.

#### Day 2 completion criteria

- The server starts through a documented command.
- A health check passes.
- Text and image requests work through the application client.
- Warm requests are faster than command-line cold starts.

### Day 3 — Reliable ecommerce workflows

#### Engineer 1 — Prompts and schemas

Time: 2 hours

Tasks:

1. Define strict schemas for:
   - Product attributes
   - Generated descriptions
   - Category selection
   - Search tags
2. Require `null` or `unknown` for attributes that cannot be verified.
3. Add prompt rules that prohibit invented:
   - Materials
   - Certifications
   - Medical or safety claims
   - Prices
   - Warranty terms
   - Availability
4. Add examples of valid structured output.
5. Run the Day 1 evaluation prompts against the improved templates.

Deliverable:

- Versioned ecommerce prompts and machine-validatable response schemas.

#### Engineer 2 — Validation and failure handling

Time: 2 hours

Tasks:

1. Validate all structured responses before returning or storing them.
2. Add one controlled retry for malformed JSON.
3. Handle:
   - Missing images
   - Unsupported file formats
   - Server unavailable
   - Request timeout
   - Empty response
   - Invalid JSON
4. Add unit tests using mocked server responses.
5. Add at least one real local integration test.
6. Ensure errors are logged without exposing sensitive customer data.

Deliverable:

- A client layer that rejects or safely handles invalid model output.

#### Day 3 completion criteria

- Invalid model output cannot silently enter application data.
- Common failure conditions produce clear errors.
- Automated tests cover successful and failed requests.

### Day 4 — Application integration and release readiness

#### Engineer 1 — First end-to-end workflow

Time: 2 hours

Tasks:

1. Integrate one complete workflow:

   ```text
   Product image and supplied details
             ↓
   Attribute extraction
             ↓
   Human review and correction
             ↓
   Title, description, category, and tags
             ↓
   Save approved result
   ```

2. Ensure generated content is not published automatically.
3. Add loading, success, validation, and error states where applicable.
4. Confirm user corrections override generated values.
5. Test the workflow with at least three products.

Deliverable:

- One functioning ecommerce workflow with human approval.

#### Engineer 2 — Final verification and documentation

Time: 2 hours

Tasks:

1. Run the complete automated and manual validation suite.
2. Record:
   - Server startup time
   - Text response latency
   - Image response latency
   - Memory usage
   - JSON success rate
   - Results across representative products
3. Fix release-blocking issues only; add non-critical issues to the backlog.
4. Update `README.md` with setup, startup, test, and troubleshooting steps.
5. Document known limitations.
6. Create the next-week backlog.

Deliverable:

- A tested and documented local ecommerce AI component ready for continued
  application development.

#### Day 4 completion criteria

- One workflow passes end-to-end testing.
- Setup can be reproduced using the documentation.
- Release-blocking issues are resolved or clearly documented.
- The next phase has a prioritized backlog.

## 4. Required handoff format

At the end of every session, create or update a handoff note using this format:

```markdown
# Engineering handoff — YYYY-MM-DD — Engineer 1 or Engineer 2

## Completed
- Work completed during this session

## Verification
- Commands run and their results

## Current state
- What works
- What remains incomplete

## Files changed
- Relevant files and directories

## Issues and decisions
- Bugs, limitations, assumptions, and decisions

## Next action
- Exact first task for the next engineer
```

Handoff notes should be stored under `docs/records/handoffs/`. The next engineer should
read the latest note before making changes.

## 5. Final target after four days

At the end of Day 4, the project should have:

- A validated lightweight text-and-vision model.
- A persistent local inference server.
- A reusable ecommerce AI client layer.
- Strict schemas and output validation.
- Safe error and timeout handling.
- Automated tests and representative product evaluations.
- One end-to-end workflow with human approval.
- Complete setup, usage, limitation, and handoff documentation.
