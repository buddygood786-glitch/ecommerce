import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { MongoClient } from '../apps/backend/node_modules/mongodb/lib/index.js';
import { createApp } from '../apps/backend/src/app.js';
const product = { category:'shirt',subcategory:'formal shirt',audience:'men',attributes:{color:'blue',material:'cotton'} };
const output = { title:'Blue Cotton Shirt',description:'A blue cotton shirt.' };
test('API, MongoDB, draft approval and auxiliary workflows', async t => {
  const client = new MongoClient(process.env.MONGODB_URI || 'mongodb://127.0.0.1:27017',{serverSelectionTimeoutMS:3000});
  await client.connect();
  const db = client.db(`promoterx_test_${Date.now()}`);
  let fail = false, online = true;
  const server = createApp({
    collection:() => db.collection('generations'), pingDatabase:async () => true,
    modelHealth:async () => ({status:online ? 'ok' : 'offline',name:'test-model',stage:'test'}),
    generateWithModel:async () => { if (fail) throw Object.assign(new Error('Invalid model JSON'),{code:'invalid_output',attempts:[]}); return {output,rawOutput:JSON.stringify(output),attempts:[]}; },
    extractProduct:async () => ({subcategory:'formal shirt',color:'blue',attributes:{material:'cotton'}}),
    summarizeReviews:async reviews => [{index:0,quote:reviews[0]}],
  }).listen(0,'127.0.0.1');
  await once(server,'listening');
  t.after(async () => { await new Promise(resolve => server.close(resolve)); await db.dropDatabase(); await client.close(); });
  const base = `http://127.0.0.1:${server.address().port}`;
  const request = async (path,body,method = 'POST') => {
    const response = await fetch(base + path,{method:body ? method : 'GET',headers:{'Content-Type':'application/json'},body:body ? JSON.stringify(body) : undefined});
    return { status:response.status, body:await response.json() };
  };
  assert.equal((await request('/api/health')).body.ready,true);
  const created = await request('/api/generations',product);
  assert.equal(created.status,201); assert.equal(created.body.reviewStatus,'draft'); assert.equal(created.body.approvedOutput,null);
  const id = created.body.id;
  const invalid = await request(`/api/generations/${id}`,{action:'approve',revision:0,output:{title:'Red Shirt',description:'A red shirt.'}},'PATCH');
  assert.equal(invalid.status,400);
  const approved = await request(`/api/generations/${id}`,{action:'approve',revision:0,output},'PATCH');
  assert.equal(approved.status,200); assert.equal(approved.body.reviewStatus,'approved');
  assert.equal((await request(`/api/generations/${id}`,{action:'save',revision:0,output},'PATCH')).status,409);
  const profile = await request('/api/preferences',{events:[{action:'purchase',product}]});
  assert.equal(profile.status,201);
  const matches = await request('/api/recommendations',{preferencesId:profile.body.id});
  assert.equal(matches.body.recommendations[0].score,9);
  assert.match(matches.body.recommendations[0].explanation,/blue/);
  const saved = await request(`/api/generations/${id}`,{action:'save',revision:1,output},'PATCH');
  assert.equal(saved.body.approvedOutput,null);
  assert.equal((await request('/api/recommendations',{preferencesId:profile.body.id})).body.recommendations.length,0);
  const extraction = await request('/api/extractions',{category:'shirt',specification:'A blue cotton shirt'});
  assert.equal(extraction.body.requiresConfirmation,true);
  assert.equal((await request('/api/extractions',{category:'shirt',image:'not-an-image'})).status,400);
  const imageFacts = await request('/api/extractions',{category:'shirt',image:'data:image/png;base64,iVBORw0KGgo='});
  assert.equal(imageFacts.body.candidate.attributes.material,null);
  const mixedFacts = await request('/api/extractions',{category:'shirt',specification:'A blue shirt',image:'data:image/png;base64,iVBORw0KGgo='});
  assert.equal(mixedFacts.body.candidate.attributes.material,null);
  const suppliedFacts = await request('/api/extractions',{category:'shirt',specification:'A blue cotton shirt',image:'data:image/png;base64,iVBORw0KGgo='});
  assert.equal(suppliedFacts.body.candidate.attributes.material,'cotton');
  const audienceEdit = await request(`/api/generations/${id}`,{action:'approve',revision:2,output:{title:'Blue Shirt for Women',description:'A blue cotton shirt.'}},'PATCH');
  assert.equal(audienceEdit.status,400);

  const reviews = await request('/api/review-summaries',{reviews:['The sleeves are long.','The color is accurate.']});
  assert.equal(reviews.body.highlights[0].quote,'The sleeves are long.');
  assert.equal((await request('/api/activity')).body.length,2);
  fail = true;
  const failure = await request('/api/generations',product);
  assert.equal(failure.status,502); assert.equal(failure.body.reviewStatus,'unavailable');
  assert.equal((await request('/api/generations')).body.length,2);
  online = false;
  const health = await request('/api/health');
  assert.equal(health.status,200); assert.equal(health.body.mongodb,'ok'); assert.equal(health.body.ready,false);
  assert.equal((await request('/api/generations',product)).status,503);
  assert.equal((await request('/api/generations/not-an-id')).status,400);
  assert.equal((await request('/api/unknown')).status,404);
  assert.equal((await fetch(base + '/api/generations',{method:'POST',headers:{Origin:'https://untrusted.example','Content-Type':'application/json'},body:JSON.stringify(product)})).status,403);
  assert.equal((await fetch(base + '/api/generations',{method:'POST',headers:{'Content-Type':'application/json'},body:'{'})).status,400);
});
