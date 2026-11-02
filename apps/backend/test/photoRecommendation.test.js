import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { ObjectId } from 'mongodb';
import { createApp } from '../src/app.js';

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
      for (const [key, amount] of Object.entries(update.$inc || {})) record[key] = (record[key] || 0) + amount;
      return record;
    },
  });
}

async function startServer(overrides) {
  const records = [];
  const server = createApp({
    collection: makeCollection(records),
    pingDatabase: async () => true,
    modelHealth: async () => ({ status: 'ok', name: 'test-model', stage: 'ready' }),
    reviewModelHealth: async () => ({ status: 'ok', name: 'test-review-model', stage: 'ready' }),
    ...overrides,
  }).listen(0, '127.0.0.1');
  await once(server, 'listening');
  const base = `http://127.0.0.1:${server.address().port}`;
  const json = async (path, body, method = 'POST') => {
    const response = await fetch(`${base}${path}`, { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    return { status: response.status, body: await response.json() };
  };
  return { server, json };
}

test('POST /api/generations with photo_recommendation mode calls the dedicated model function and stores recommendedFor', async t => {
  let receivedProduct;
  const { server, json } = await startServer({
    generatePhotoRecommendation: async product => {
      receivedProduct = product;
      return { output: { title: 'White Sneaker', description: 'A white leather sneaker.', recommendedFor: 'Casual everyday wear.' }, rawOutput: '{}', attempts: [{}] };
    },
    generateWithModel: async () => { throw new Error('should not be called for photo_recommendation mode'); },
    generateFromImage: async () => { throw new Error('should not be called for photo_recommendation mode'); },
  });
  t.after(async () => new Promise(resolve => server.close(resolve)));

  const payload = { category: 'shoe', subcategory: null, audience: 'unisex', attributes: {}, inputMode: 'photo_recommendation', specification: null, image: 'data:image/png;base64,iVBORw0KGgo=' };
  const result = await json('/api/generations', payload);
  assert.equal(result.status, 201);
  assert.equal(result.body.status, 'success');
  assert.equal(result.body.inputMode, 'photo_recommendation');
  assert.equal(result.body.promptVersion, 'product-photo-recommendation-v1');
  assert.deepEqual(result.body.output, { title: 'White Sneaker', description: 'A white leather sneaker.', recommendedFor: 'Casual everyday wear.' });
  assert.equal(receivedProduct.category, 'shoe');
  assert.equal(result.body.image, undefined, 'the raw image must never be persisted on the record');
});

test('PATCH approve for a photo_recommendation draft requires recommendedFor', async t => {
  const { server, json } = await startServer({
    generatePhotoRecommendation: async () => ({ output: { title: 'White Sneaker', description: 'A white leather sneaker.', recommendedFor: 'Casual everyday wear.' }, rawOutput: '{}', attempts: [{}] }),
  });
  t.after(async () => new Promise(resolve => server.close(resolve)));

  const payload = { category: 'shoe', subcategory: null, audience: 'unisex', attributes: {}, inputMode: 'photo_recommendation', specification: null, image: 'data:image/png;base64,iVBORw0KGgo=' };
  const created = await json('/api/generations', payload);

  const missingField = await json(`/api/generations/${created.body.id}`, { action: 'approve', revision: 0, output: { title: 'White Sneaker', description: 'A white leather sneaker.' } }, 'PATCH');
  assert.equal(missingField.status, 400);

  const approved = await json(`/api/generations/${created.body.id}`, { action: 'approve', revision: 0, output: { title: 'White Sneaker', description: 'A white leather sneaker.', recommendedFor: 'Casual everyday wear.' } }, 'PATCH');
  assert.equal(approved.status, 200);
  assert.equal(approved.body.reviewStatus, 'approved');
  assert.equal(approved.body.approvedOutput.recommendedFor, 'Casual everyday wear.');
});
