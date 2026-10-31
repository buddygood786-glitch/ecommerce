import express from 'express';
import cors from 'cors';
import { ObjectId } from 'mongodb';
import { randomUUID } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { generationsCollection, pingDatabase } from './db.js';
import { generateWithModel, generateFromImage, modelHealth, reviewModelHealth, extractProduct, summarizeReviews, summarizeManyReviews, countReviewBatches, REVIEW_BATCH_SIZE, BulkSummaryCancelled, recommendationExplanationEnabled, generateRecommendationExplanations } from './modelClient.js';
import { cleanText, validateGrounding, validateCopy, validateProductInput, validateImage, categoryFields, retainSupportedExtractionFacts } from './validation.js';
import { installAuth } from './auth.js';
import { SUPPORTED_TASKS, routeTask } from './router.js';

// apps/backend/src/app.js -> repo root is three levels up.
const repoRoot = join(dirname(fileURLToPath(import.meta.url)), '..', '..', '..');
const metricsRoot = join(repoRoot, 'docs', 'records', 'review-summarization-module', 'metrics');
// Static manifest, not a directory scan: these are specific, already-curated
// evaluation runs (see docs/records/review-summarization-module/README.md),
// and the display order/labels below tell the training story in sequence
// rather than however the filesystem happens to list them.
const performanceManifest = [
  { path: 'base-model/frozen-test-200', stage: 'Base model', dataset: 'Frozen test (200)' },
  { path: 'v2-grammar-fixed-discarded/frozen-test-200', stage: 'v2 (discarded — rigid template)', dataset: 'Frozen test (200)' },
  { path: 'v3-checkpoint-selection/checkpoint-45', stage: 'v3 checkpoint-45', dataset: 'Validation (30)' },
  { path: 'v3-checkpoint-selection/checkpoint-90', stage: 'v3 checkpoint-90 (selected)', dataset: 'Validation (30)' },
  { path: 'v3-checkpoint-selection/checkpoint-135', stage: 'v3 checkpoint-135', dataset: 'Validation (30)' },
  { path: 'v3-final-accepted/frozen-test-200', stage: 'v3 checkpoint-90 (final, accepted)', dataset: 'Frozen test (200)' },
  { path: 'base-model/spotcheck-18', stage: 'Base model', dataset: 'Real-review spot-check (18)' },
  { path: 'v3-final-accepted/spotcheck-18', stage: 'v3 checkpoint-90 (final, accepted)', dataset: 'Real-review spot-check (18)' },
];

export function createApp(overrides = {}) {
  const deps = { collection: generationsCollection, pingDatabase, generateWithModel, generateFromImage, modelHealth, reviewModelHealth, extractProduct, summarizeReviews, summarizeManyReviews, recommendationExplanationEnabled, generateRecommendationExplanations, ...overrides };
  const app = express();
  const allowed = new Set([process.env.FRONTEND_ORIGIN || 'http://localhost:5173', 'http://127.0.0.1:5173']);
  // Local application: reject cross-origin mutations even when the browser sends a simple request.
  app.use((req, res, next) => {
    if (req.headers.origin && !allowed.has(req.headers.origin)) return res.status(403).json({ error: 'Origin is not allowed' });
    next();
  });
  app.use(cors({ origin: [...allowed], credentials: true }));
  app.use(express.json({ limit: '8mb' }));
  app.use((req, res, next) => {
    res.set('Cache-Control', 'no-store');
    if (['POST','PATCH'].includes(req.method) && !req.is('application/json')) return res.status(415).json({ error: 'Content-Type must be application/json' });
    next();
  });
  installAuth(app, process.env.APP_PASSWORD);
  const validate = fn => { try { return fn(); } catch (error) { throw Object.assign(error, { status: 400 }); } };
  const idOf = id => {
    if (!/^[a-f\d]{24}$/i.test(id)) throw Object.assign(new Error('Invalid record ID'), { status: 400 });
    return new ObjectId(id);
  };
  async function recordFor(id) {
    const record = await deps.collection().findOne({ _id: idOf(id) });
    if (!record) throw Object.assign(new Error('Record not found'), { status: 404 });
    return record;
  }
  let inferenceBusy = false;
  async function infer(fn) {
    if (inferenceBusy) throw Object.assign(new Error('The local model is busy. Please try again shortly.'), { status: 429 });
    inferenceBusy = true;
    try {
      const model = await deps.modelHealth();
      if (model.status !== 'ok') throw Object.assign(new Error(`Model is ${model.status}. Check the model startup configuration.`), { status: 503, code: 'model_unavailable' });
      return await fn(model);
    } finally { inferenceBusy = false; }
  }
  // In-memory only: bulk summarization is a local, single-user, in-process
  // job, not a durable queue. Jobs disappear on server restart, which is
  // fine for this app's scope.
  const bulkJobs = new Map();
  let bulkJobRunning = false;
  app.get('/api/health', async (_req, res) => {
    const [db, model, reviewModel] = await Promise.all([deps.pingDatabase().catch(() => false), deps.modelHealth().catch(() => ({ status: 'offline', name: null, stage: 'unknown' })), deps.reviewModelHealth().catch(() => ({ status: 'offline' }))]);
    res.json({ service: 'promoterx', api: 'ok', mongodb: db ? 'ok' : 'error', model: model.status, modelInfo: model, reviewModel: reviewModel.status, ready: db && model.status === 'ok' });
  });
  async function runProductCopywriting(product) {
    const isPhoto = product.inputMode === 'photo';
    return infer(async model => {
      const started = performance.now();
      let generated, failure;
      try { generated = await (isPhoto ? deps.generateFromImage(product) : deps.generateWithModel(product)); } catch (error) { failure = error; }
      // Photo-mode output is unverified against any confirmed fact baseline; never persist the raw image.
      const { image, ...productForRecord } = product;
      const doc = {
        requestId: randomUUID(), task: 'product_copywriting', ...productForRecord,
        method: isPhoto ? 'vision_direct' : 'grounded',
        promptVersion: isPhoto ? 'product-photo-v1' : 'product-copy-v2', rawOutput: generated?.rawOutput || failure?.attempts?.at(-1)?.rawOutput || null,
        output: generated?.output || null, attempts: generated?.attempts || failure?.attempts || [],
        draft: generated?.output || null, approvedOutput: null, reviewStatus: generated ? 'draft' : 'unavailable', revision: 0,
        status: generated ? 'success' : (failure.code || 'invalid_output'), error: failure?.message || null,
        model, latencyMs: Math.round(performance.now() - started), createdAt: new Date(), updatedAt: new Date(),
      };
      const saved = await deps.collection().insertOne(doc);
      return serialize({ ...doc, _id: saved.insertedId });
    });
  }
  app.post('/api/generations', async (req, res) => {
    const product = validate(() => validateProductInput(req.body));
    const record = await runProductCopywriting(product);
    res.status(record.status === 'success' ? 201 : 502).json(record);
  });
  app.get('/api/generations', async (req, res) => {
    const limit = Math.min(Math.max(Number.parseInt(req.query.limit, 10) || 20, 1), 100);
    const query = { task: 'product_copywriting' };
    if (req.query.before) query._id = { $lt: idOf(req.query.before) };
    const records = await deps.collection().find(query).sort({ _id: -1 }).limit(limit).toArray();
    res.json(records.map(serialize));
  });
  app.get('/api/catalog', async (req, res) => {
    const limit = Math.min(Math.max(Number.parseInt(req.query.limit, 10) || 24, 1), 100);
    const query = { task: 'product_copywriting', reviewStatus: 'approved' };
    if (req.query.category) {
      if (!Object.hasOwn(categoryFields, req.query.category)) throw Object.assign(new Error('category must be shirt, pants, or shoe'), { status: 400 });
      query.category = req.query.category;
    }
    if (req.query.before) query._id = { $lt: idOf(req.query.before) };
    const records = await deps.collection().find(query).sort({ _id: -1 }).limit(limit).toArray();
    res.json(records.map(serialize));
  });
  app.get('/api/generations/:id', async (req, res) => res.json(serialize(await recordFor(req.params.id))));
  app.patch('/api/generations/:id', async (req, res) => {
    const record = await recordFor(req.params.id);
    if (record.task !== 'product_copywriting' || record.status !== 'success') throw Object.assign(new Error('This record cannot be reviewed'), { status: 409 });
    const revision = req.body?.revision;
    if (!Number.isInteger(revision) || revision < 0) throw Object.assign(new Error('A valid revision is required'), { status: 400 });
    const action = req.body.action;
    if (!['save','approve'].includes(action)) throw Object.assign(new Error('action must be save or approve'), { status: 400 });
    // Photo-mode drafts have no confirmed attributes to check facts against; only structural checks apply.
    const draft = validate(() => record.inputMode === 'photo' ? validateCopy(req.body.output) : validateGrounding(record, req.body.output));
    const changes = { draft, reviewStatus: action === 'approve' ? 'approved' : 'draft', approvedOutput: action === 'approve' ? draft : null, approvedAt: action === 'approve' ? new Date() : null, updatedAt: new Date() };
    const updated = await deps.collection().findOneAndUpdate({ _id: record._id, revision }, { $set: changes, $inc: { revision: 1 } }, { returnDocument: 'after' });
    if (!updated) throw Object.assign(new Error('This draft changed elsewhere. Reopen it before saving.'), { status: 409 });
    res.json(serialize(updated));
  });
  app.post('/api/extractions', async (req, res) => {
    const input = validate(() => {
      const category = req.body?.category;
      if (!Object.hasOwn(categoryFields, category)) throw new Error('Select a supported category');
      const specification = cleanText(req.body.specification, 'specification', { max: 1200 });
      const image = req.body.image ? validateImage(req.body.image) : undefined;
      if (!specification && !image) throw new Error('Enter a specification or select an image');
      return { category, specification, image };
    });
    await infer(async model => {
      const candidate = await deps.extractProduct(input);
      // Apply field and size checks without treating extracted values as verified facts.
      const cleaned = validateProductInput({ category: input.category, subcategory: candidate.subcategory || input.category, audience: 'unisex', attributes: { ...candidate.attributes, color: candidate.color || candidate.attributes?.color || 'unknown' } });
      if (cleaned.attributes.color === 'unknown') cleaned.attributes.color = null;
      retainSupportedExtractionFacts(cleaned, input.specification);
      res.json({ candidate: cleaned, requiresConfirmation: true, model });
    });
  });
  function parseReviewSummaryInput(body) {
    const category = cleanText(body?.category, 'category', { required: true });
    if (!Object.hasOwn(categoryFields, category)) throw new Error('category must be shirt, pants, or shoe');
    // Capped at REVIEW_BATCH_SIZE, not 20: training only ever used groups
    // of 2-4 (scripts/generate_review_summarization_data.py's
    // GROUP_SIZES), but manual testing (with max_tokens scaled to input
    // size, see modelClient.js) found output stays clean through 6. Past
    // that it degrades gradually — dropped facts, then sentiment
    // misattribution — not a hard cliff, but not worth exposing past the
    // verified point in a single call. Use /api/review-summaries/bulk for
    // larger review sets.
    if (!Array.isArray(body?.reviews) || body.reviews.length < 1 || body.reviews.length > REVIEW_BATCH_SIZE) throw new Error(`Supply 1–${REVIEW_BATCH_SIZE} reviews. Past that this model starts dropping or misreading points — use bulk summarization instead for more.`);
    return { category, reviews: body.reviews.map(text => cleanText(text, 'review', { required: true, max: 600 })) };
  }
  async function runReviewSummarization(category, reviews) {
    const model = await deps.reviewModelHealth();
    if (model.status !== 'ok') throw Object.assign(new Error('The review-summarization model is unavailable. Start it with npm run dev:up.'), { status: 503, code: 'model_unavailable' });
    const { summary } = await deps.summarizeReviews(category, reviews);
    const doc = { task: 'review_summarization', category, reviews, summary, method: 'generative', model, createdAt: new Date() };
    const saved = await deps.collection().insertOne(doc);
    return serialize({ ...doc, _id: saved.insertedId });
  }
  app.post('/api/review-summaries', async (req, res) => {
    const { category, reviews } = validate(() => parseReviewSummaryInput(req.body));
    const record = await runReviewSummarization(category, reviews);
    res.status(201).json(record);
  });
  // Large review sets (more than REVIEW_BATCH_SIZE) can't go through one
  // model call -- see /api/review-summaries above. This chunks into
  // REVIEW_BATCH_SIZE-sized groups, summarizes each, then recursively
  // re-summarizes the results until one summary is left. Dozens of
  // sequential model calls take minutes, not seconds, so this runs as a
  // background job the client polls rather than one long blocking request.
  function parseBulkReviewSummaryInput(body) {
    const category = cleanText(body?.category, 'category', { required: true });
    if (!Object.hasOwn(categoryFields, category)) throw new Error('category must be shirt, pants, or shoe');
    if (!Array.isArray(body?.reviews) || body.reviews.length < 1 || body.reviews.length > 500) throw new Error('Supply 1–500 reviews');
    return { category, reviews: body.reviews.map(text => cleanText(text, 'review', { required: true, max: 600 })) };
  }
  async function startBulkReviewSummarization(category, reviews) {
    const model = await deps.reviewModelHealth();
    if (model.status !== 'ok') throw Object.assign(new Error('The review-summarization model is unavailable. Start it with npm run dev:up.'), { status: 503, code: 'model_unavailable' });
    if (bulkJobRunning) throw Object.assign(new Error('A bulk summary is already running. Wait for it to finish before starting another.'), { status: 429 });
    bulkJobRunning = true;
    const jobId = randomUUID();
    const totalBatches = countReviewBatches(reviews.length);
    const job = { status: 'running', reviewCount: reviews.length, totalBatches, completedBatches: 0, currentLevel: 0, result: null, error: null, cancelled: false, createdAt: new Date() };
    bulkJobs.set(jobId, job);
    deps.summarizeManyReviews(category, reviews, progress => { job.completedBatches++; job.currentLevel = progress.level; }, () => job.cancelled)
      .then(async result => {
        // Set result before flipping status, not after: a poll landing in
        // between (while the Mongo insert is still in flight) would see
        // status:'done' with result still null and crash the frontend,
        // which always reads bulkJob.result once status is 'done'.
        const doc = { task: 'review_summarization', category, reviews, summary: result.summary, sentenceCount: result.sentenceCount, levels: result.levels, method: 'generative_bulk', model, createdAt: new Date() };
        const saved = await deps.collection().insertOne(doc);
        job.result = serialize({ ...doc, _id: saved.insertedId });
        job.status = 'done';
      })
      .catch(error => {
        job.status = error instanceof BulkSummaryCancelled ? 'cancelled' : 'error';
        job.error = error.message;
      })
      .finally(() => { bulkJobRunning = false; });
    return { jobId, totalBatches };
  }
  app.post('/api/review-summaries/bulk', async (req, res) => {
    const { category, reviews } = validate(() => parseBulkReviewSummaryInput(req.body));
    const { jobId, totalBatches } = await startBulkReviewSummarization(category, reviews);
    res.status(202).json({ jobId, totalBatches });
  });
  app.get('/api/review-summaries/bulk/:jobId', async (req, res) => {
    const job = bulkJobs.get(req.params.jobId);
    if (!job) throw Object.assign(new Error('Bulk summary job not found'), { status: 404 });
    res.json(job);
  });
  app.post('/api/review-summaries/bulk/:jobId/cancel', async (req, res) => {
    const job = bulkJobs.get(req.params.jobId);
    if (!job) throw Object.assign(new Error('Bulk summary job not found'), { status: 404 });
    if (job.status === 'running') job.cancelled = true;
    res.json(job);
  });
  app.get('/api/model-performance', async (_req, res) => {
    const rows = await Promise.all(performanceManifest.map(async entry => {
      try {
        const summary = JSON.parse(await readFile(join(metricsRoot, entry.path, 'summary.json'), 'utf8'));
        return { ...entry, ...summary };
      } catch { return { ...entry, error: 'summary.json not found on disk' }; }
    }));
    res.json(rows);
  });
  app.get('/api/activity', async (_req, res) => {
    const records = await deps.collection().find({ task: { $in: ['review_summarization', 'preference_prediction'] } }).sort({ _id: -1 }).limit(20).toArray();
    res.json(records.map(serialize));
  });
  function parsePreferenceEvents(body) {
    if (!Array.isArray(body?.events) || !body.events.length || body.events.length > 100) throw new Error('Supply 1–100 product interactions');
    return body.events.map(event => {
      if (!['view','like','purchase'].includes(event.action)) throw new Error('Action must be view, like, or purchase');
      return { action: event.action, product: validateProductInput(event.product) };
    });
  }
  async function runPreferencePrediction(events) {
    const totals = {};
    const weights = { view: 1, like: 2, purchase: 3 };
    for (const { action, product } of events) {
      for (const [field, value] of Object.entries({ category: product.category, color: product.attributes.color, material: product.attributes.material, use_case: product.attributes.use_case })) {
        if (!value) continue;
        const normalized = value.toLowerCase();
        totals[field] ??= Object.create(null);
        totals[field][normalized] = (totals[field][normalized] || 0) + weights[action];
      }
    }
    const preferences = Object.entries(totals).map(([field, values]) => ({ field, values: Object.entries(values).map(([value, score]) => ({ value, score })).sort((a,b) => b.score - a.score || a.value.localeCompare(b.value)) }));
    const doc = { task: 'preference_prediction', method: 'weighted_interactions', events, preferences, createdAt: new Date() };
    const saved = await deps.collection().insertOne(doc);
    return serialize({ ...doc, _id: saved.insertedId });
  }
  app.post('/api/preferences', async (req, res) => {
    const events = validate(() => parsePreferenceEvents(req.body));
    const record = await runPreferencePrediction(events);
    res.status(201).json(record);
  });
  async function runRecommendations(preferencesId) {
    const profile = await recordFor(preferencesId || '');
    if (profile.task !== 'preference_prediction') throw Object.assign(new Error('Select a preference profile'), { status: 400 });
    const products = await deps.collection().find({ task: 'product_copywriting', reviewStatus: 'approved' }).sort({ _id: -1 }).limit(100).toArray();

    let recommendations = products.map(product => {
      const reasons = [];
      let score = 0;
      for (const preference of profile.preferences) {
        const value = preference.field === 'category' ? product.category : product.attributes[preference.field];
        const match = preference.values.find(item => item.value === value?.toLowerCase());
        if (match) { score += match.score; reasons.push({ field: preference.field, value, score: match.score }); }
      }
      return {
        id: product._id.toString(),
        output: product.approvedOutput,
        score,
        reasons,
        explanation: reasons.length ? `Matches your recorded preferences: ${reasons.map(reason => `${reason.field.replaceAll('_',' ')}: ${reason.value}`).join('; ')}.` : 'No matching preferences in the supplied interactions.',
        productEvidence: {
          category: product.category,
          subcategory: product.subcategory,
          attributes: product.attributes,
        },
      };
    }).filter(item => item.score > 0).sort((a,b) => b.score - a.score).slice(0,10);

    let explanationMethod = 'weighted_fact_matching';
    if (recommendations.length && deps.recommendationExplanationEnabled()) {
      const explanations = await deps.generateRecommendationExplanations(
        recommendations.map(item => ({
          product: item.productEvidence,
          matches: item.reasons,
        })),
      );
      if (
        !Array.isArray(explanations)
        || explanations.length !== recommendations.length
        || explanations.some(value => typeof value !== 'string' || !value.trim())
      ) {
        throw Object.assign(new Error('Adapter 4 returned an invalid explanation batch'), {
          status: 503,
          code: 'recommendation_explanation_unavailable',
        });
      }
      recommendations = recommendations.map((item, index) => ({
        ...item,
        explanation: explanations[index].trim(),
      }));
      explanationMethod = 'recommendation_explanation_lora';
    }

    return {
      recommendations: recommendations.map(({ productEvidence, ...item }) => ({
        ...item,
        explanationMethod,
      })),
      method: 'weighted_fact_matching',
      explanationMethod,
      catalogCount: products.length,
    };
  }
  app.post('/api/recommendations', async (req, res) => {
    res.json(await runRecommendations(req.body?.preferencesId));
  });
  // Single dispatch point across every task module -- useful for the demo
  // and for anything that wants to call a task by name instead of knowing
  // which REST route it lives behind. Each entry re-runs the exact same
  // parse+run functions the dedicated routes above use, so there's one
  // implementation of each task's behavior, not two. Bulk review
  // summarization starts its background job and returns the jobId, the
  // same as its own route -- it doesn't block for the result.
  const taskRegistry = {
    product_copywriting: payload => runProductCopywriting(validate(() => validateProductInput(payload))),
    review_summarization: payload => {
      const { category, reviews } = validate(() => parseReviewSummaryInput(payload));
      return runReviewSummarization(category, reviews);
    },
    review_summarization_bulk: payload => {
      const { category, reviews } = validate(() => parseBulkReviewSummaryInput(payload));
      return startBulkReviewSummarization(category, reviews);
    },
    preference_prediction: payload => {
      const events = validate(() => parsePreferenceEvents(payload));
      return runPreferencePrediction(events);
    },
    recommendations: payload => runRecommendations(payload?.preferencesId),
  };
  app.get('/api/route', (_req, res) => res.json({ tasks: SUPPORTED_TASKS }));
  app.post('/api/route', async (req, res) => {
    const { task, payload } = req.body || {};
    const result = await routeTask(taskRegistry, task, payload || {});
    res.json({ task, result });
  });
  app.use('/api', (_req, res) => res.status(404).json({ error: 'API endpoint not found' }));
  app.use((error, _req, res, _next) => {
    const status = error.status || (error.name?.startsWith('Mongo') ? 503 : 500);
    res.status(status).json({ status: status === 503 ? 'service_unavailable' : 'error', error: status >= 500 && !error.code && status !== 503 ? 'The request failed. Please try again.' : error.message });
  });
  return app;
}
function serialize(record) {
  return { ...record, _id: record._id?.toString(), id: record._id?.toString() };
}
