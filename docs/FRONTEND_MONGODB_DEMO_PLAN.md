> Historical document. For the implementation as of 2026-09-10, see [CURRENT_STATUS.md](CURRENT_STATUS.md) and the [root README](../README.md). Model deployment claims below must not be assumed to describe this checkout.

# PromoterX frontend and MongoDB demo plan

## Goal

Build a small live demonstration for the `product_copywriting` module. A user enters verified product attributes, the local model generates a title and description, and the application stores both the input and output in MongoDB. The demo must show generation history and must not expose database credentials in the browser.

## Demo scope

Support these categories:

- Shirts
- Pants
- Shoes

The demo does not require authentication, editing, image upload, adapter training, DPO, analytics dashboards, or production deployment. The current model is the untrained base model unless trained adapter weights are actually available.

## Architecture

```text
React frontend (localhost:5173)
        |
        | HTTP JSON
        v
Express backend (localhost:3000)
        |                    |
        |                    +--> MongoDB
        |                         database: promoterx
        |                         collection: generations
        |
        +--> llama.cpp server
             http://127.0.0.1:8080
```

The React application must never connect directly to MongoDB. The backend owns the MongoDB URI, validates requests, calls the model, and stores records.

## Recommended stack

### Frontend

- React
- Vite
- Plain CSS or a small existing component library
- Native `fetch` for API calls

### Backend

- Node.js
- Express
- Official `mongodb` Node.js driver
- `cors` and `dotenv`

### Database

Use one of:

1. Local MongoDB Community Server for the safest offline demo; or
2. MongoDB Atlas if the connection and network access are tested before the demo.

MongoDB Compass may be opened during the demo to show stored documents.

## Repository layout

```text
apps/
|-- frontend/
|   |-- src/
|   |   |-- components/
|   |   |   |-- ProductForm.jsx
|   |   |   |-- GeneratedOutput.jsx
|   |   |   |-- GenerationHistory.jsx
|   |   |   `-- StatusBanner.jsx
|   |   |-- api.js
|   |   |-- App.jsx
|   |   `-- styles.css
|   |-- .env.example
|   `-- package.json
|
`-- backend/
    |-- src/
    |   |-- db.js
    |   |-- modelClient.js
    |   |-- validation.js
    |   `-- server.js
    |-- .env.example
    `-- package.json
```

## Two input modes

The implemented form offers:

1. `Guided form`: select a category and enter individual structured attributes.
2. `Describe product`: type a complete specification, select category/audience, and add optional comma-separated verified features.

Both modes store the exact input mode and specification in MongoDB. Typed mode still applies the global unsupported-marketing validator and preserves rejected raw output.
## Frontend design

Use a clean single-page layout.

### Header

Show:

- PromoterX
- “Grounded Product Copywriting Demo”
- Model status indicator
- Database status indicator

### Left panel: product input

Required fields:

- Category: shirt, pants, or shoe
- Subcategory
- Audience: men, women, or unisex
- Color

Optional shared fields:

- Material
- Fit
- Pattern
- Closure
- Use case
- Features, entered as comma-separated values

Category-specific fields:

#### Shirt

- Sleeve
- Collar

#### Pants

- Rise
- Length
- Waistband
- Pockets

#### Shoe

- Upper material
- Sole material
- Toe shape
- Heel type

Empty optional fields must be submitted as `null` or omitted. Do not invent defaults.

Buttons:

- Generate copy
- Clear form

Disable Generate while a request is running.

### Right panel: generated result

Show:

- Generated title
- Generated description
- Grounding warning: “AI-generated content must be reviewed before publishing.”
- Model name
- Response latency
- Save status
- Raw-output warning if the model did not return valid JSON

The backend should save successful and failed generations automatically, so the demo always preserves evidence.

### Bottom section: history

Display the latest 20 records:

| Time | Category | Audience | Input summary | Generated title | Status | Latency |
| --- | --- | --- | --- | --- | --- | --- |

Add a Refresh button. Clicking a row may open a simple detail panel showing the full input, raw output, and parsed output.

## Request contract

The frontend sends only verified input attributes:

```json
{
  "category": "shirt",
  "subcategory": "formal shirt",
  "audience": "men",
  "attributes": {
    "color": "navy blue",
    "material": "cotton",
    "fit": "regular",
    "sleeve": "long sleeve",
    "pattern": "solid",
    "collar": "spread collar",
    "closure": "button",
    "features": [],
    "use_case": "office"
  }
}
```

## Successful response

```json
{
  "id": "68b1234567890abc12345678",
  "status": "success",
  "output": {
    "title": "Men's Navy Cotton Regular-Fit Formal Shirt",
    "description": "A navy blue cotton formal shirt with a regular fit, long sleeves, a spread collar, and button closure."
  },
  "model": {
    "name": "Qwen3-VL-2B-Instruct-Q4_K_M",
    "stage": "base"
  },
  "latencyMs": 842
}
```

## API endpoints

### `GET /api/health`

Return backend, MongoDB, and model-server health:

```json
{
  "api": "ok",
  "mongodb": "ok",
  "model": "ok"
}
```

### `POST /api/generations`

1. Validate the product input.
2. Build the fixed product-copywriting prompt.
3. Call the local llama.cpp endpoint.
4. Preserve the raw response.
5. Parse and validate title and description.
6. Store the complete record in MongoDB.
7. Return the stored record.

### `GET /api/generations?limit=20`

Return the newest records, sorted by `createdAt` descending. Cap the limit at 100.

### `GET /api/generations/:id`

Return one complete record for the detail view.

Do not add update or delete endpoints for the demo unless time remains.

## MongoDB design

Database:

```text
promoterx
```

Collection:

```text
generations
```

Document example:

```json
{
  "_id": "MongoDB ObjectId",
  "requestId": "generated UUID",
  "task": "product_copywriting",
  "category": "shirt",
  "subcategory": "formal shirt",
  "audience": "men",
  "attributes": {
    "color": "navy blue",
    "material": "cotton",
    "fit": "regular",
    "sleeve": "long sleeve",
    "pattern": "solid",
    "collar": "spread collar",
    "closure": "button",
    "features": [],
    "use_case": "office"
  },
  "promptVersion": "product-copy-v1",
  "rawOutput": "raw model response",
  "output": {
    "title": "Men's Navy Cotton Regular-Fit Formal Shirt",
    "description": "A navy blue cotton formal shirt with a regular fit, long sleeves, a spread collar, and button closure."
  },
  "status": "success",
  "error": null,
  "model": {
    "name": "Qwen3-VL-2B-Instruct-Q4_K_M",
    "stage": "base",
    "adapter": null
  },
  "generation": {
    "temperature": 0,
    "maxTokens": 160
  },
  "latencyMs": 842,
  "createdAt": "MongoDB Date"
}
```

Allowed status values:

- `success`
- `invalid_input`
- `model_unavailable`
- `invalid_output`
- `database_error`

Create an index for history queries:

```javascript
await collection.createIndex({ createdAt: -1 });
```

Optional indexes:

```javascript
await collection.createIndex({ category: 1, createdAt: -1 });
await collection.createIndex({ status: 1, createdAt: -1 });
```

## Environment variables

### Backend `.env.example`

```dotenv
PORT=3000
FRONTEND_ORIGIN=http://localhost:5173
MONGODB_URI=mongodb://127.0.0.1:27017
MONGODB_DATABASE=promoterx
MODEL_BASE_URL=http://127.0.0.1:8080
MODEL_NAME=Qwen3-VL-2B-Instruct-Q4_K_M
MODEL_STAGE=base
MODEL_TIMEOUT_MS=120000
```

### Frontend `.env.example`

```dotenv
VITE_API_BASE_URL=http://localhost:3000
```

Never place `MONGODB_URI` in the frontend environment. Do not commit real credentials.

## Backend MongoDB connection

Create one reusable `MongoClient`, not a new client for every request:

```javascript
import { MongoClient } from "mongodb";

const client = new MongoClient(process.env.MONGODB_URI, {
  serverSelectionTimeoutMS: 5000
});

let database;

export async function connectDatabase() {
  await client.connect();
  database = client.db(process.env.MONGODB_DATABASE);
  await database.collection("generations").createIndex({ createdAt: -1 });
  return database;
}

export function generationsCollection() {
  if (!database) throw new Error("MongoDB is not connected");
  return database.collection("generations");
}
```

## Model prompt

The backend, not the browser, owns the fixed prompt:

```text
You generate grounded ecommerce product copy.
Use only facts present in the supplied JSON.
Do not invent materials, comfort, durability, waterproofing, certifications,
brands, prices, warranty, or availability.
Omit null and missing attributes.
Return raw JSON only using exactly this schema:
{"title":"...","description":"..."}
```

Append the validated product JSON after this instruction. Use temperature `0` for a repeatable demo.

## Model integration behavior

The backend should call the OpenAI-compatible llama.cpp endpoint. It must:

- Set a 120-second timeout.
- Preserve the exact raw model response.
- Strip no content before saving `rawOutput`.
- Parse JSON separately.
- Require non-empty string `title` and `description`.
- Mark malformed responses as `invalid_output` rather than pretending success.
- Never automatically publish generated content.

## React API helper

```javascript
const API_BASE = import.meta.env.VITE_API_BASE_URL;

export async function generateProductCopy(payload) {
  const response = await fetch(`${API_BASE}/api/generations`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });

  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || "Generation failed");
  }
  return data;
}

export async function listGenerations() {
  const response = await fetch(`${API_BASE}/api/generations?limit=20`);
  if (!response.ok) throw new Error("Could not load generation history");
  return response.json();
}
```

## UI states

The frontend must visibly handle:

- Initial empty form
- Invalid or missing required fields
- Generating/loading
- Successful result
- Model server unavailable
- MongoDB unavailable
- Model returned invalid JSON
- History empty
- History loaded

Do not display a blank screen or raw stack trace on errors.

## Validation rules

Backend minimum validation:

- Category must be `shirt`, `pants`, or `shoe`.
- Audience must be `men`, `women`, or `unisex`.
- Subcategory and color are required strings.
- Attribute keys must come from an allowed list.
- Features must be an array of strings.
- Reject excessively long values.
- Remove unknown top-level fields.
- Do not accept HTML as product data.

The frontend may provide friendly validation, but backend validation is authoritative.

## Installation outline

### Frontend

```powershell
npm create vite@latest apps/frontend -- --template react
cd apps/frontend
npm install
npm run dev
```

### Backend

```powershell
mkdir apps/backend
cd apps/backend
npm init -y
npm install express mongodb cors dotenv
```

Add `"type": "module"` to the backend `package.json`.

## Startup order

1. Start MongoDB.
2. Start the llama.cpp model server.
3. Start the Express backend.
4. Confirm `GET http://localhost:3000/api/health` reports all systems healthy.
5. Start the React frontend.
6. Generate and verify at least one shirt, pants, and shoe record.
7. Confirm all three appear in MongoDB and in frontend history.

## Demo script

1. Open the health/status header and show Model: Online and Database: Online.
2. Enter a shirt with several verified attributes.
3. Click Generate copy.
4. Show the generated title, description, latency, and review warning.
5. Open history and show that the request was saved.
6. Repeat with a pants or shoe example containing a missing material.
7. Show that the model omitted the missing material instead of inventing it.
8. Optionally open MongoDB Compass and show the stored input, raw output, parsed output, model stage, and timestamp.

## Must-have work for tomorrow

Implement these first:

1. Product form for three categories.
2. Generate button and loading state.
3. Express generation endpoint.
4. Local model call.
5. MongoDB insert.
6. Generated result card.
7. Latest-20 history list.
8. Health and readable error states.

Only if time remains:

- Filtering history
- Detail modal
- Copy-to-clipboard buttons
- Dark mode
- Charts
- Editing or deleting records

## Demo acceptance checklist

- React never receives MongoDB credentials.
- Backend, database, and model health checks pass.
- Shirt, pants, and shoe forms generate requests.
- Input and exact raw output are stored.
- Parsed title and description are stored separately.
- Invalid model JSON is preserved and shown as an error.
- History reloads records from MongoDB.
- Empty optional fields are not invented by the UI.
- Generated content carries a human-review warning.
- At least three end-to-end examples are tested before the demo.
- The full demo can be restarted from written commands.

## Official references

- React documentation: https://react.dev/
- Express routing: https://expressjs.com/en/guide/routing.html
- Express JSON middleware: https://expressjs.com/en/guide/using-middleware.html
- MongoDB Node.js driver: https://www.mongodb.com/docs/drivers/node/current/
- MongoClient connection guidance: https://www.mongodb.com/docs/drivers/node/current/connect/mongoclient/
