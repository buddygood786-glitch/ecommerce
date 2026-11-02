import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { ObjectId } from 'mongodb';
import { createApp } from '../src/app.js';
import { SUPPORTED_TASKS, UnsupportedTaskError, routeTask } from '../src/router.js';

function makeCollection(records) {
  return () => ({
    insertOne: async document => {
      const _id = new ObjectId();
      records.push({ ...document, _id });
      return { insertedId: _id };
    },
    findOne: async filter => records.find(record => record._id.equals(filter._id)) || null,
    findOneAndUpdate: async (filter, update) => {
      const record = records.find(item => item._id.equals(filter._id) && item.revision === filter.revision);
      if (!record) return null;
      Object.assign(record, update.$set);
      for (const [key, amount] of Object.entries(update.$inc || {})) record[key] += amount;
      return record;
    },
    find: query => {
      let limit = Infinity;
      const cursor = {
        sort() { return this; },
        limit(value) { limit = value; return this; },
        toArray: async () => records
          .filter(record => Object.entries(query).every(([key, value]) =>
            Array.isArray(value?.$in) ? value.$in.includes(record[key]) : record[key] === value))
          .slice(0, limit),
      };
      return cursor;
    },
  });
}

test('routeTask rejects unknown tasks without touching the registry', async () => {
  await assert.rejects(routeTask({}, 'not_a_real_task', {}), UnsupportedTaskError);
  await assert.rejects(routeTask({}, 'not_a_real_task', {}), error => error.status === 400 && SUPPORTED_TASKS.every(task => error.message.includes(task)));
});

test('POST /api/route dispatches to the same logic as each dedicated endpoint', async t => {
  const records = [];
  const server = createApp({
    collection: makeCollection(records),
    pingDatabase: async () => true,
    modelHealth: async () => ({ status: 'ok', name: 'test-model', stage: 'ready' }),
    reviewModelHealth: async () => ({ status: 'ok', name: 'test-review-model', stage: 'ready' }),
    generateWithModel: async () => ({ output: { title: 'Blue Shirt', description: 'A blue cotton shirt.' }, rawOutput: '{}', attempts: [{}] }),
    generateFromImage: async () => ({ output: { title: 'Photo Shirt', description: 'A shirt shown in the photo.' }, rawOutput: '{}', attempts: [{}] }),
    generatePhotoRecommendation: async () => ({ output: { title: 'Photo Shirt', description: 'A shirt shown in the photo.', recommendedFor: 'Women looking for a shirt for everyday wear.' }, rawOutput: '{}', attempts: [{}] }),
    summarizeReviews: async () => ({ summary: 'Reviewers like the fit but some found it ran small.' }),
    summarizeManyReviews: async (_category, _reviews, onProgress) => { onProgress({ level: 0 }); return { summary: 'Combined summary.', sentenceCount: 1, levels: 1 }; },
    recommendationExplanationEnabled: () => false,
  }).listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(async () => new Promise(resolve => server.close(resolve)));
  const base = `http://127.0.0.1:${server.address().port}`;
  const postJson = async (path, body) => {
    const response = await fetch(`${base}${path}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    return { status: response.status, body: await response.json() };
  };

  const list = await fetch(`${base}/api/route`).then(r => r.json());
  assert.deepEqual(list.tasks, SUPPORTED_TASKS);

  const product = { category: 'shirt', subcategory: 'shirt', audience: 'men', attributes: { color: 'blue', material: 'cotton' } };
  const directGeneration = await postJson('/api/generations', product);
  const routedGeneration = await postJson('/api/route', { task: 'product_copywriting', payload: product });
  assert.equal(routedGeneration.status, 200);
  assert.equal(routedGeneration.body.task, 'product_copywriting');
  assert.deepEqual(routedGeneration.body.result.output, directGeneration.body.output);
  assert.equal(routedGeneration.body.result.status, 'success');

  const image = 'data:image/png;base64,iVBORw0KGgo=';
  const oldPhoto = await postJson('/api/generations', { category: 'shirt', audience: 'women', attributes: {}, inputMode: 'photo', image });
  assert.equal(oldPhoto.status, 201);
  assert.deepEqual(oldPhoto.body.output, { title: 'Photo Shirt', description: 'A shirt shown in the photo.' });
  assert.equal(Object.hasOwn(records.at(-1), 'image'), false);

  const photoRecommendation = await postJson('/api/generations', { category: 'shirt', audience: 'women', attributes: {}, inputMode: 'photo_recommendation', image });
  assert.equal(photoRecommendation.status, 201);
  assert.equal(photoRecommendation.body.output.recommendedFor, 'Women looking for a shirt for everyday wear.');
  assert.equal(Object.hasOwn(records.at(-1), 'image'), false);
  const approvedRecommendation = await fetch(`${base}/api/generations/${photoRecommendation.body.id}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action: 'approve', revision: 0, output: photoRecommendation.body.output }),
  });
  assert.equal(approvedRecommendation.status, 200);
  assert.equal((await approvedRecommendation.json()).approvedOutput.recommendedFor, photoRecommendation.body.output.recommendedFor);

  const reviewPayload = { category: 'shirt', reviews: ['Runs a little small', 'Great fit overall'] };
  const directSummary = await postJson('/api/review-summaries', reviewPayload);
  const routedSummary = await postJson('/api/route', { task: 'review_summarization', payload: reviewPayload });
  assert.equal(routedSummary.body.result.summary, directSummary.body.summary);

  const eventsPayload = { events: [{ action: 'purchase', product: { category: 'shirt', subcategory: 'formal shirt', audience: 'men', attributes: { color: 'blue', material: 'cotton' } } }] };
  const routedPreferences = await postJson('/api/route', { task: 'preference_prediction', payload: eventsPayload });
  assert.equal(routedPreferences.status, 200);
  assert.equal(routedPreferences.body.result.preferences[0].field, 'category');

  const routedRecommendations = await postJson('/api/route', { task: 'recommendations', payload: { preferencesId: routedPreferences.body.result.id } });
  assert.equal(routedRecommendations.body.result.method, 'weighted_fact_matching');

  const bulkPayload = { category: 'shirt', reviews: ['Runs small', 'Great fit', 'Fabric feels thin', 'Color matches photos'] };
  const routedBulk = await postJson('/api/route', { task: 'review_summarization_bulk', payload: bulkPayload });
  assert.equal(routedBulk.status, 200);
  assert.ok(routedBulk.body.result.jobId);
  assert.ok(routedBulk.body.result.totalBatches >= 1);

  const unsupported = await postJson('/api/route', { task: 'not_a_real_task', payload: {} });
  assert.equal(unsupported.status, 400);
  assert.match(unsupported.body.error, /Unsupported task/);
});
