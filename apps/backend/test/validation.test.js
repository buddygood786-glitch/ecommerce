import test from 'node:test';
import assert from 'node:assert/strict';
import { parseModelOutput, validateGrounding, validatePhotoRecommendation, validateProductInput, validateImage } from '../src/validation.js';
const input = overrides => ({ category:'shirt',subcategory:'formal shirt',audience:'men',attributes:{color:'blue',material:'cotton'}, ...overrides });
const product = validateProductInput(input());
test('cleans facts, ignores unknown and wrong-category fields', () => {
  const value = validateProductInput(input({attributes:{color:' blue ',upper_material:'leather',unknown:'drop'}}));
  assert.equal(value.attributes.color,'blue'); assert.equal(value.attributes.upper_material,undefined); assert.equal(value.attributes.unknown,undefined);
});
test('rejects invalid input modes, category, audience and missing color', () => {
  for (const body of [input({inputMode:'unknown'}),input({category:'toString'}),input({audience:'children'}),input({attributes:{}}),null,[],input({attributes:[]})]) assert.throws(() => validateProductInput(body));
});
test('limits list entries instead of silently truncating', () => assert.throws(() => validateProductInput(input({attributes:{color:'blue',features:Array(13).fill('button')}})),/at most 12/));
test('parses fenced JSON but rejects extra prose, extra fields and oversized copy', () => {
  assert.deepEqual(parseModelOutput('```json\n{"title":"Blue Shirt","description":"A blue shirt."}\n```'),{title:'Blue Shirt',description:'A blue shirt.'});
  for (const raw of ['Here is {"title":"Blue Shirt","description":"A blue shirt."}', '{"title":"A","description":"B","price":10}',JSON.stringify({title:'a'.repeat(181),description:'shirt'})]) assert.throws(() => parseModelOutput(raw));
});
test('rejects contradictory color and material', () => assert.throws(() => validateGrounding(product,{title:'Red Leather Shirt',description:'A red leather shirt.'}),/Unsupported/));
test('rejects unsupported commercial and marketing claims', () => {
  for (const claim of ['BrandXYZ','priced at $29','lifetime warranty','waterproof','premium','certified','available now','silk']) assert.throws(() => validateGrounding(product,{title:'Blue Cotton Shirt',description:`A blue cotton shirt ${claim}.`}),/Unsupported/);
});
test('accepts category-specific shoe materials without generic material', () => {
  const shoe = validateProductInput(input({category:'shoe',subcategory:'sneaker',audience:'unisex',attributes:{color:'black',upper_material:'leather',sole_material:'rubber'}}));
  assert.equal(validateGrounding(shoe,{title:'Black Shoe',description:'A black shoe with a leather upper and rubber sole.'}).title,'Black Shoe');
});
test('rejects missing attributes, and keeps category and color', () => {
  for (const description of ['A blue cotton shirt with a collar.','A cotton shirt.']) assert.throws(() => validateGrounding(product,{title:'Cotton Shirt',description}));
});
test('raw specification does not authorize unconfirmed claims', () => {
  const typed = validateProductInput(input({inputMode:'description',specification:'A premium blue shirt'}));
  assert.throws(() => validateGrounding(typed,{title:'Premium Blue Shirt',description:'A blue shirt.'}),/Unsupported/);
});
test('confirmed feature claims are accepted', () => {
  const value = validateProductInput(input({attributes:{color:'blue',features:['breathable']}}));
  assert.equal(validateGrounding(value,{title:'Blue Shirt',description:'A breathable blue shirt.'}).title,'Blue Shirt');
});
test('validates image type, magic bytes and size', () => {
  assert.throws(() => validateImage('https://example.com/image.jpg'));
  assert.throws(() => validateImage('data:image/png;base64,SGVsbG8='));
  assert.equal(validateImage('data:image/png;base64,iVBORw0KGgo='),'data:image/png;base64,iVBORw0KGgo=');
});
test('supports image recommendations without changing the existing photo input mode', () => {
  const image = 'data:image/png;base64,iVBORw0KGgo=';
  const originalPhoto = validateProductInput({ category:'shirt', audience:'women', attributes:{}, inputMode:'photo', image });
  const recommendationPhoto = validateProductInput({ category:'shirt', audience:'women', attributes:{}, inputMode:'photo_recommendation', image });
  assert.equal(originalPhoto.inputMode, 'photo');
  assert.equal(recommendationPhoto.inputMode, 'photo_recommendation');
  assert.equal(recommendationPhoto.audience, 'women');
  assert.equal(validatePhotoRecommendation({
    title:'Blue Shirt',
    description:'A blue shirt with a simple design.',
    recommendedFor:'Women looking for a simple shirt for everyday wear.',
  }).recommendedFor, 'Women looking for a simple shirt for everyday wear.');
  for (const output of [
    { title:'Shirt', description:'A shirt.' },
    { title:'Shirt', description:'A shirt.', recommendedFor:'', price:20 },
    { title:'Shirt', description:'A shirt.', recommendedFor:'x'.repeat(501) },
  ]) assert.throws(() => validatePhotoRecommendation(output));
});

test('accepts supplied sneaker identity without requiring the generic word shoe', () => {
  const shoe = validateProductInput(input({category:'shoe',subcategory:'sneaker',audience:'unisex',attributes:{color:'white',upper_material:'leather',sole_material:'rubber'}}));
  assert.equal(validateGrounding(shoe,{title:'White Leather Sneaker',description:'A white leather sneaker with rubber sole.'}).title,'White Leather Sneaker');
});

test('rejects material reassignment between upper and sole in both word orders', () => {
  const shoe = validateProductInput(input({category:'shoe',subcategory:'sneaker',audience:'women',attributes:{color:'black',upper_material:'leather',sole_material:'rubber'}}));
  for (const description of [
    'A black sneaker with a rubber upper and leather sole.',
    'A black sneaker with an upper made from rubber and sole made from leather.',
    'A black sneaker with an upper in rubber.',
  ]) assert.throws(() => validateGrounding(shoe,{title:'Black Sneaker',description}),/contradicts.*upper material/);
  for (const description of [
    'A black sneaker with a leather upper and rubber sole.',
    'A black sneaker with an upper made from leather and sole made from rubber.',
  ]) assert.doesNotThrow(() => validateGrounding(shoe,{title:'Black Sneaker',description}));
});
test('preserves multiword material values and shared component materials', () => {
  const shoe = validateProductInput(input({category:'shoe',subcategory:'sneaker',attributes:{color:'black',upper_material:'synthetic leather',sole_material:'synthetic rubber'}}));
  assert.doesNotThrow(() => validateGrounding(shoe,{title:'Black Sneaker',description:'A black sneaker with a synthetic leather upper and synthetic rubber sole.'}));
});
test('rejects contradictory audiences while allowing matching possessives', () => {
  const women = validateProductInput(input({audience:'women'}));
  for (const title of ['Blue Shirt for Men',"Blue Men's Shirt",'Blue Unisex Shirt']) assert.throws(() => validateGrounding(women,{title,description:'A blue cotton shirt.'}),/contradicts.*audience/);
  assert.doesNotThrow(() => validateGrounding(women,{title:"Blue Women's Shirt",description:'A blue cotton shirt.'}));
});
test('requires source-text evidence for material candidates, including mixed image requests', async () => {
  const { retainSupportedExtractionFacts } = await import('../src/validation.js');
  const candidate = () => ({attributes:{material:'cotton',fit:'regular',color:'blue'}});
  assert.equal(retainSupportedExtractionFacts(candidate(),'A blue shirt').attributes.material,null);
  assert.equal(retainSupportedExtractionFacts(candidate(),'A blue cotton shirt').attributes.material,'cotton');
  assert.equal(retainSupportedExtractionFacts(candidate(),'Not cotton.').attributes.material,null);
  assert.equal(retainSupportedExtractionFacts(candidate(),'').attributes.material,null);
});
