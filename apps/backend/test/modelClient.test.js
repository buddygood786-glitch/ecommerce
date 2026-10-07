import test from 'node:test';
import assert from 'node:assert/strict';
import { generateWithModel, modelHealth, summarizeReviews } from '../src/modelClient.js';
import { validateProductInput } from '../src/validation.js';
const product = validateProductInput({category:'shirt',subcategory:'shirt',audience:'men',attributes:{color:'blue',material:'cotton'}});
const response = content => new Response(JSON.stringify({choices:[{message:{content}}]}),{headers:{'Content-Type':'application/json'}});
test('retries a rejected generation once and records both attempts', async t => {
  let calls = 0;
  t.mock.method(globalThis,'fetch',async () => response(++calls === 1 ? '{"title":"Red Shirt","description":"A red shirt."}' : '{"title":"Blue Shirt","description":"A blue cotton shirt."}'));
  const result = await generateWithModel(product);
  assert.equal(result.attempts.length,2); assert.equal(result.output.title,'Blue Shirt');
});
test('stops after two malformed outputs', async t => {
  let calls = 0;
  t.mock.method(globalThis,'fetch',async () => { calls++; return response('broken'); });
  await assert.rejects(generateWithModel(product),error => error.code === 'invalid_output' && error.attempts.length === 2);
  assert.equal(calls,2);
});
test('does not retry offline model or timeout', async t => {
  let calls = 0;
  t.mock.method(globalThis,'fetch',async () => { calls++; throw new DOMException('timeout','TimeoutError'); });
  await assert.rejects(generateWithModel(product),/timed out/); assert.equal(calls,1);
});
test('detects model identity mismatch', async t => {
  t.mock.method(globalThis,'fetch',async url => new Response(JSON.stringify(url.endsWith('/health') ? {status:'ok'} : {data:[{id:'different-model'}]})));
  assert.equal((await modelHealth()).status,'mismatch');
});
test('review summary returns the generated sentence', async t => {
  t.mock.method(globalThis,'fetch',async () => response('The shirt feels soft, though it runs small.'));
  assert.deepEqual(await summarizeReviews('shirt',['feels soft','runs small']),{summary:'The shirt feels soft, though it runs small.'});
});
test('review summary rejects an empty response', async t => {
  t.mock.method(globalThis,'fetch',async () => response('   '));
  await assert.rejects(summarizeReviews('shirt',['feels soft']),error => error.code === 'invalid_output');
});
test('review summary surfaces model_unavailable on a non-ok response', async t => {
  t.mock.method(globalThis,'fetch',async () => new Response('', {status:503}));
  await assert.rejects(summarizeReviews('shirt',['feels soft']),error => error.code === 'model_unavailable');
});
