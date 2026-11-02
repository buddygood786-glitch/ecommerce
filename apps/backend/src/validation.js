export const categoryFields = {
  shirt: ['sleeve', 'collar'],
  pants: ['rise', 'length', 'waistband', 'pockets'],
  shoe: ['upper_material', 'sole_material', 'toe_shape', 'heel_type'],
};
const commonKeys = ['color', 'material', 'fit', 'pattern', 'closure', 'features', 'use_case'];
export function cleanText(value, field, { required = false, max = 120 } = {}) {
  if (value === undefined || value === null || value === '') {
    if (required) throw new Error(`${field} is required`);
    return null;
  }
  if (typeof value !== 'string') throw new Error(`${field} must be text`);
  const text = value.trim();
  if (!text && required) throw new Error(`${field} is required`);
  if (text.length > max) throw new Error(`${field} is too long (maximum ${max})`);
  if (/[<>\x00-\x08]/.test(text)) throw new Error(`${field} contains unsupported characters`);
  return text || null;
}
export function validateProductInput(body) {
  if (!body || typeof body !== 'object' || Array.isArray(body)) throw new Error('A JSON product object is required');
  const inputMode = body.inputMode ?? 'guided';
  if (!['guided', 'description', 'image', 'photo', 'photo_recommendation'].includes(inputMode)) throw new Error('Invalid input mode');
  const isPhotoMode = inputMode === 'photo' || inputMode === 'photo_recommendation';
  const category = cleanText(body.category, 'category', { required: true });
  if (!Object.hasOwn(categoryFields, category)) throw new Error('category must be shirt, pants, or shoe');
  const audience = cleanText(body.audience, 'audience', { required: true });
  if (!['men', 'women', 'unisex'].includes(audience)) throw new Error('audience must be men, women, or unisex');
  const subcategory = cleanText(body.subcategory, 'subcategory', { required: !isPhotoMode });
  if (!body.attributes || typeof body.attributes !== 'object' || Array.isArray(body.attributes)) throw new Error('attributes must be an object');
  const attributes = {};
  for (const key of [...commonKeys, ...categoryFields[category]]) {
    const value = body.attributes[key];
    if (key === 'features' || key === 'pockets') {
      if (value != null && !Array.isArray(value)) throw new Error(`${key} must be a list`);
      if (value?.length > 12) throw new Error(`${key} supports at most 12 items`);
      attributes[key] = (value || []).map(item => cleanText(item, key, { required: true }));
    } else attributes[key] = cleanText(value, key, { required: key === 'color' && !isPhotoMode });
  }
  const specification = cleanText(body.specification, 'specification', { max: 1200, required: inputMode === 'description' });
  // Photo mode skips attribute confirmation: the model writes directly from the image and the
  // result is unverified against any fact baseline, unlike every other input mode.
  const image = isPhotoMode ? validateImage(body.image) : undefined;
  // Extraction is only a suggestion: confirmed attributes are the source of truth.
  return { inputMode, specification, category, subcategory, audience, attributes, ...(image ? { image } : {}) };
}
export function parseJSON(raw) {
  if (typeof raw !== 'string') throw new Error('Model response must be text');
  const text = raw.trim().replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '');
  try { return JSON.parse(text); } catch { throw new Error('Model response is not valid JSON'); }
}
export function validateCopy(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('Copy must be a JSON object');
  if (Object.keys(value).some(key => !['title', 'description'].includes(key))) throw new Error('Copy supports only title and description');
  return {
    title: cleanText(value.title, 'title', { required: true, max: 180 }),
    description: cleanText(value.description, 'description', { required: true, max: 1200 }),
  };
}
export function validatePhotoRecommendation(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('Photo recommendation must be a JSON object');
  if (Object.keys(value).some(key => !['title', 'description', 'recommendedFor'].includes(key))) throw new Error('Photo recommendation supports only title, description, and recommendedFor');
  return {
    title: cleanText(value.title, 'title', { required: true, max: 180 }),
    description: cleanText(value.description, 'description', { required: true, max: 1200 }),
    recommendedFor: cleanText(value.recommendedFor, 'recommendedFor', { required: true, max: 500 }),
  };
}
export const parseModelOutput = raw => validateCopy(parseJSON(raw));
const normalize = text => text.toLowerCase().replace(/[’']/g, '').replace(/[^\p{L}\p{N}]+/gu, ' ').trim();
const tokens = text => normalize(text).split(/\s+/).filter(Boolean);
const grammaticalWords = new Set('a an the and with in of for from to is are has have this these featuring features feature comes made its it includes include designed by product pair color coloured colored material fabric fit pattern closure sleeve sleeves collar rise length waistband pockets upper sole toe heel use case'.split(' '));
export function validateGrounding(product, candidate) {
  const output = validateCopy(candidate);
  const values = [product.category, product.subcategory, product.audience, ...Object.values(product.attributes || {}).flat()].filter(Boolean);
  const facts = values.join(' ');
  const supplied = new Set(tokens(facts));
  for (const token of tokens(product.category || '')) { supplied.add(token + 's'); if (token.endsWith('s')) supplied.add(token.slice(0,-1)); }
  const audienceWords = { men:['men','mens'], women:['women','womens'], unisex:['unisex','men','mens','women','womens'] };
  for (const word of audienceWords[product.audience] || []) supplied.add(word);
  const text = `${output.title} ${output.description}`;
  for (const word of tokens(text).filter(word => ['men','mens','women','womens','unisex'].includes(word))) {
    if (!audienceWords[product.audience]?.includes(word)) throw new Error(`Copy contradicts the supplied audience: ${product.audience}`);
  }
  validateMaterialRoles(product, text);
  for (const token of tokens(text)) {
    if (!supplied.has(token) && !grammaticalWords.has(token)) throw new Error(`Unsupported word or claim: ${token}. Use only confirmed product facts.`);
  }
  // Field labels must not introduce an attribute that was never supplied.
  const fields = { collar: /\bcollar\b/i, sleeve: /\bsleeves?\b/i, fit: /\bfit\b/i, rise: /\brise\b/i, length: /\blength\b/i, waistband: /\bwaistband\b/i, upper_material: /\bupper\b/i, sole_material: /\bsole\b/i, toe_shape: /\btoe\b/i, heel_type: /\bheel\b/i };
  for (const [key, pattern] of Object.entries(fields)) {
    if (pattern.test(text) && !product.attributes?.[key] && !values.some(value => pattern.test(String(value)))) throw new Error(`Model invented the missing ${key} attribute`);
  }
  if (/\b(fabric|made from)\b/i.test(text) && !product.attributes?.material && !product.attributes?.upper_material && !product.attributes?.sole_material) throw new Error('Model invented the missing material attribute');
  // Keep the principal identity in the final copy; omitted optional facts are allowed.
  const actual = new Set(tokens(text));
  const contains = fact => tokens(fact).every(token => actual.has(token) || actual.has(`${token}s`));
  if (product.category && !contains(product.category) && !(product.subcategory && contains(product.subcategory))) throw new Error('Copy must include the supplied category or subcategory');
  if (product.attributes?.color && !contains(product.attributes.color)) throw new Error(`Copy must include the supplied ${product.attributes.color}`);
  return output;
}
// Catch reassignment of a supplied material to the wrong shoe component.
// This supplements vocabulary checks; it is not a general semantic verifier.
function validateMaterialRoles(product, text) {
  const attributes = product.attributes || {};
  const values = ['material','upper_material','sole_material'].map(field => attributes[field]).filter(Boolean);
  const terms = [...new Set(values.flatMap(value => [normalize(value), ...tokens(value)]))]
    .filter(term => term && !grammaticalWords.has(term)).sort((a,b) => b.length - a.length);
  if (!terms.length) return;
  const material = `(?:${terms.join('|')})`;
  const content = normalize(text);
  for (const [field, role] of [['upper_material','upper'],['sole_material','sole']]) {
    const expected = ` ${normalize(attributes[field] || '')} `;
    const patterns = [new RegExp(`\\b(${material}) (?:${role}s?)\\b`, 'g'), new RegExp(`\\b${role}s? (?:(?:is|are) (?:made (?:from|of) )?|made (?:from|of) |in )(${material})\\b`, 'g')];
    for (const pattern of patterns) {
      for (const match of content.matchAll(pattern)) {
        if (!expected.includes(` ${match[1]} `)) throw new Error(`Copy contradicts the supplied ${field.replaceAll('_',' ')}: ${attributes[field] || 'unknown'}`);
      }
    }
  }
}

export function retainSupportedExtractionFacts(candidate, specification) {
  const source = ` ${normalize(specification || '')} `;
  for (const field of ['material','upper_material','sole_material','use_case','fit']) {
    const value = candidate.attributes[field];
    if (!value) continue;
    const fact = normalize(value);
    const present = source.includes(` ${fact} `);
    const denied = source.includes(` not ${fact} `) || source.includes(` no ${fact} `);
    if (!present || denied) candidate.attributes[field] = null;
  }
  return candidate;
}

export function validateImage(value) {
  if (typeof value !== 'string' || value.length > 7_000_000 || !/^data:image\/(jpeg|png|webp);base64,[A-Za-z0-9+/]+=*$/.test(value)) throw new Error('Use a JPEG, PNG, or WebP image smaller than 5 MB');
  const bytes = Buffer.from(value.split(',')[1], 'base64');
  const mime = value.slice(5, value.indexOf(';'));
  const valid = mime === 'image/jpeg' ? bytes[0] === 255 && bytes[1] === 216 : mime === 'image/png' ? bytes.subarray(0, 8).equals(Buffer.from([137,80,78,71,13,10,26,10])) : bytes.toString('ascii', 0, 4) === 'RIFF' && bytes.toString('ascii', 8, 12) === 'WEBP';
  if (!valid || bytes.length > 5 * 1024 * 1024) throw new Error('Image contents do not match the selected format or size');
  return value;
}
