import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { ObjectId } from 'mongodb';
import { createApp } from '../src/app.js';

test('recommendation API keeps deterministic default and uses Adapter 4 only when configured', async t => {
  const records = [];
  const approvedProduct = {
    _id: new ObjectId(),
    task: 'product_copywriting',
    reviewStatus: 'approved',
    category: 'shirt',
    subcategory: 'formal shirt',
    attributes: { color: 'blue', material: 'cotton', use_case: 'casual' },
    approvedOutput: { title: 'Blue Cotton Shirt', description: 'A blue cotton shirt.' },
  };
  records.push(approvedProduct);
  const collection = () => ({
    insertOne: async document => {
      const _id = new ObjectId();
      records.push({ ...document, _id });
      return { insertedId: _id };
    },
    findOne: async filter => records.find(record => record._id.equals(filter._id)) || null,
    find: query => {
      let limit = Infinity;
      const cursor = {
        sort() { return this; },
        limit(value) { limit = value; return this; },
        toArray: async () => records
          .filter(record => Object.entries(query).every(([key, value]) => record[key] === value))
          .slice(0, limit),
      };
      return cursor;
    },
  });
  let adapterEnabled = false;
  let adapterFails = false;
  let sentEvidence;
  const server = createApp({
    collection,
    pingDatabase: async () => true,
    recommendationExplanationEnabled: () => adapterEnabled,
    generateRecommendationExplanations: async recommendations => {
      if (adapterFails) {
        throw Object.assign(new Error('Adapter 4 inference service is unavailable'), {
          status: 503,
          code: 'recommendation_explanation_unavailable',
        });
      }
      sentEvidence = recommendations;
      return recommendations.map(
        () => 'This blue cotton shirt matches your recorded color and material preferences.',
      );
    },
  }).listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(async () => new Promise(resolve => server.close(resolve)));

  const base = `http://127.0.0.1:${server.address().port}`;
  const post = async (path, body) => {
    const response = await fetch(`${base}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    return { status: response.status, body: await response.json() };
  };
  const profile = await post('/api/preferences', {
    events: [{
      action: 'purchase',
      product: {
        category: 'shirt',
        subcategory: 'formal shirt',
        audience: 'men',
        attributes: { color: 'blue', material: 'cotton', use_case: 'casual' },
      },
    }],
  });
  assert.equal(profile.status, 201);

  const baseline = await post('/api/recommendations', { preferencesId: profile.body.id });
  assert.equal(baseline.body.explanationMethod, 'weighted_fact_matching');
  assert.match(baseline.body.recommendations[0].explanation, /color: blue/);

  adapterEnabled = true;
  const adapted = await post('/api/recommendations', { preferencesId: profile.body.id });
  assert.equal(adapted.body.explanationMethod, 'recommendation_explanation_lora');
  assert.equal(adapted.body.recommendations[0].explanationMethod, 'recommendation_explanation_lora');
  assert.match(adapted.body.recommendations[0].explanation, /material preferences/);
  assert.equal(sentEvidence[0].product.category, 'shirt');
  assert.deepEqual(
    sentEvidence[0].matches.map(match => match.field),
    ['category', 'color', 'material', 'use_case'],
  );
  assert.equal(Object.hasOwn(adapted.body.recommendations[0], 'productEvidence'), false);

  adapterFails = true;
  const unavailable = await post('/api/recommendations', { preferencesId: profile.body.id });
  assert.equal(unavailable.status, 503);
  assert.match(unavailable.body.error, /Adapter 4 inference service is unavailable/);
});
