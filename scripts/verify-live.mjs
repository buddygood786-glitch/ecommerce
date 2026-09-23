import assert from 'node:assert/strict';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
const api = process.env.PROMOTERX_API_URL || 'http://127.0.0.1:3000';
const report = { date:new Date().toISOString(), checks:[] };
async function post(path,body) {
  const response = await fetch(api + path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal:AbortSignal.timeout(260000)});
  const value = await response.json();
  if (!response.ok) throw new Error(`${path}: ${JSON.stringify(value)}`);
  return value;
}
try {
  const health = await (await fetch(api + '/api/health')).json(); assert.equal(health.ready,true); report.model = health.modelInfo;
  for (const product of [
    {category:'shirt',subcategory:'shirt',audience:'men',attributes:{color:'blue',material:'cotton'}},
    {category:'pants',subcategory:'pants',audience:'unisex',attributes:{color:'black',material:'cotton',rise:'mid',length:'ankle'}},
    {category:'shoe',subcategory:'sneaker',audience:'unisex',attributes:{color:'white',upper_material:'leather',sole_material:'rubber'}},
  ]) {
    const result = await post('/api/generations',product);
    assert.equal(result.reviewStatus,'draft'); assert.equal(result.approvedOutput,null);
    report.checks.push({ task:'product_copywriting',category:product.category,id:result.id,output:result.output,latencyMs:result.latencyMs });
    console.log(`PASS ${product.category}: ${result.output.title} (${result.latencyMs} ms)`);
  }
  const image = `data:image/jpeg;base64,${readFileSync(new URL('../tests/images/1533.jpg',import.meta.url)).toString('base64')}`;
  const extracted = await post('/api/extractions',{category:'shirt',image});
  assert.equal(extracted.requiresConfirmation,true);
  assert.equal(extracted.candidate.attributes.material,null);
  report.checks.push({task:'image_extraction',candidate:extracted.candidate});
  console.log('PASS image extraction requires human confirmation');
  report.status = 'passed';
} catch (error) { report.status = 'failed'; report.error = error.message; console.error(error.message); process.exitCode = 1; }
mkdirSync('.run',{recursive:true}); writeFileSync('.run/live-verification.json',JSON.stringify(report,null,2));
