import test from 'node:test';
import assert from 'node:assert/strict';
import {
  generateRecommendationExplanations,
  generatePhotoRecommendation,
  generateWithModel,
  modelHealth,
  summarizeReviews,
} from '../src/modelClient.js';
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
test('photo recommendation returns title, description and recommendedFor', async t => {
  t.mock.method(globalThis,'fetch',async () => response('{"title":"White Sneaker","description":"A white leather sneaker.","recommendedFor":"Casual everyday wear."}'));
  const result = await generatePhotoRecommendation({...product,image:'data:image/png;base64,iVBORw0KGgo='});
  assert.deepEqual(result.output,{title:'White Sneaker',description:'A white leather sneaker.',recommendedFor:'Casual everyday wear.'});
});
test('photo recommendation retries once on a malformed response', async t => {
  let calls = 0;
  t.mock.method(globalThis,'fetch',async () => response(++calls === 1 ? 'not json' : '{"title":"White Sneaker","description":"A white leather sneaker.","recommendedFor":"Casual everyday wear."}'));
  const result = await generatePhotoRecommendation({...product,image:'data:image/png;base64,iVBORw0KGgo='});
  assert.equal(result.attempts.length,2); assert.equal(result.output.title,'White Sneaker');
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
test('recommendation explanations use only the configured local service', async t => {
  const previous = process.env.RECOMMENDATION_EXPLANATION_URL;
  process.env.RECOMMENDATION_EXPLANATION_URL = 'http://127.0.0.1:8090/v1/recommendation-explanations';
  t.after(() => {
    if (previous === undefined) delete process.env.RECOMMENDATION_EXPLANATION_URL;
    else process.env.RECOMMENDATION_EXPLANATION_URL = previous;
  });
  let sent;
  t.mock.method(globalThis,'fetch',async (url,options) => {
    sent = { url: String(url), body: JSON.parse(options.body) };
    return new Response(JSON.stringify({explanations:['Matches your recorded color preference for blue.']}));
  });
  const recommendations = [{product:{category:'shirt',attributes:{color:'blue'}},matches:[{field:'color',value:'blue',score:3}]}];
  assert.deepEqual(await generateRecommendationExplanations(recommendations),['Matches your recorded color preference for blue.']);
  assert.equal(sent.url,'http://127.0.0.1:8090/v1/recommendation-explanations');
  assert.deepEqual(sent.body,{recommendations});
});
test('recommendation explanations reject remote endpoints', async t => {
  const previous = process.env.RECOMMENDATION_EXPLANATION_URL;
  process.env.RECOMMENDATION_EXPLANATION_URL = 'https://example.invalid/explain';
  t.after(() => {
    if (previous === undefined) delete process.env.RECOMMENDATION_EXPLANATION_URL;
    else process.env.RECOMMENDATION_EXPLANATION_URL = previous;
  });
  await assert.rejects(
    generateRecommendationExplanations([{product:{},matches:[]}]),
    error => error.code === 'recommendation_explanation_unavailable' && /loopback/.test(error.message),
  );
});
test('recommendation explanations reject a malformed sidecar response', async t => {
  const previous = process.env.RECOMMENDATION_EXPLANATION_URL;
  process.env.RECOMMENDATION_EXPLANATION_URL = 'http://localhost:8090/v1/recommendation-explanations';
  t.after(() => {
    if (previous === undefined) delete process.env.RECOMMENDATION_EXPLANATION_URL;
    else process.env.RECOMMENDATION_EXPLANATION_URL = previous;
  });
  t.mock.method(globalThis,'fetch',async () => new Response(JSON.stringify({explanations:[]})));
  await assert.rejects(
    generateRecommendationExplanations([{product:{},matches:[]}]),
    error => error.code === 'recommendation_explanation_unavailable' && /invalid explanations/.test(error.message),
  );
});
