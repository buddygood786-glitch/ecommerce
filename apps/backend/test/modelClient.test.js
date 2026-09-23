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
test('review highlights are exact indexed quotes, invalid indices are rejected', async t => {
  t.mock.method(globalThis,'fetch',async () => response('{"indices":[1]}'));
  assert.deepEqual(await summarizeReviews(['first review','second review']),[{index:1,quote:'second review'}]);
  globalThis.fetch = async () => response('{"indices":[9]}');
  await assert.rejects(summarizeReviews(['first review']),/Invalid review/);
});
