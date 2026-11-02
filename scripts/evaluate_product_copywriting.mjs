import fs from "node:fs";
import path from "node:path";

const endpoint = process.env.MODEL_BASE_URL ?? "http://127.0.0.1:8081";
const inputFile = path.resolve(process.argv[2] ?? "data/product_copywriting/test.jsonl");
const outputDir = path.resolve(process.argv[3] ?? "docs/records/raw/product-copywriting-base-baseline");
fs.mkdirSync(outputDir, { recursive: true });

const system = `You generate grounded ecommerce product copy. Use only facts present in the supplied JSON. Do not invent materials, comfort, durability, waterproofing, certifications, brands, prices, warranty, or availability. Omit null and missing attributes. Write one concise factual description sentence. Return raw JSON only using exactly this schema: {"title":"...","description":"..."}`;
const records = fs.readFileSync(inputFile, "utf8").split(/\r?\n/).filter(Boolean).map(JSON.parse);
const normalize = (s) => String(s).toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
const tokens = (s) => new Set(normalize(s).split(/\s+/).filter(Boolean));

function tokenF1(actual, expected) {
  const a = tokens(actual); const e = tokens(expected);
  const overlap = [...a].filter((token) => e.has(token)).length;
  const precision = a.size ? overlap / a.size : 0;
  const recall = e.size ? overlap / e.size : 0;
  return precision + recall ? 2 * precision * recall / (precision + recall) : 0;
}

function score(record, output) {
  const combined = normalize(`${output.title} ${output.description}`);
  const values = Object.values(record.attributes).flatMap((value) => Array.isArray(value) ? value : [value])
    .filter((value) => value !== null && value !== "" && value !== undefined)
    .map(normalize).filter(Boolean);
  const covered = values.filter((value) => combined.includes(value)).length;
  const supplied = normalize(JSON.stringify(record));
  const risky = ["premium", "high quality", "breathable", "comfortable", "durable", "waterproof", "perfect", "ideal", "built to last"];
  const unsupported = risky.filter((claim) => combined.includes(claim) && !supplied.includes(claim));
  return {
    attribute_coverage: values.length ? covered / values.length : 1,
    title_token_f1: tokenF1(output.title, record.output.title),
    description_token_f1: tokenF1(output.description, record.output.description),
    unsupported_claims: unsupported,
    grounded: unsupported.length === 0,
  };
}

function parse(raw) {
  const cleaned = raw.trim().replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/i, "");
  const start = cleaned.indexOf("{"); const end = cleaned.lastIndexOf("}");
  if (start < 0 || end <= start) throw new Error("no JSON object");
  const value = JSON.parse(cleaned.slice(start, end + 1));
  if (typeof value.title !== "string" || typeof value.description !== "string") throw new Error("wrong schema");
  return { title: value.title.trim(), description: value.description.trim() };
}

const outputFile = path.join(outputDir, "results.jsonl");
fs.writeFileSync(outputFile, "", "utf8");
const results = [];
for (let index = 0; index < records.length; index += 1) {
  const record = records[index];
  let result;
  try {
    const response = await fetch(`${endpoint}/v1/chat/completions`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model: "local", temperature: 0, max_tokens: 160, messages: [{ role: "system", content: system }, { role: "user", content: JSON.stringify({ category: record.category, subcategory: record.subcategory, audience: record.audience, attributes: record.attributes }) }] }) });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const body = await response.json();
    const raw = body?.choices?.[0]?.message?.content ?? "";
    const output = parse(raw);
    result = { id: record.id, input: { category: record.category, subcategory: record.subcategory, audience: record.audience, attributes: record.attributes }, reference: record.output, raw_output: raw, output, format_valid: true, ...score(record, output) };
  } catch (error) {
    result = { id: record.id, input: { category: record.category, subcategory: record.subcategory, audience: record.audience, attributes: record.attributes }, reference: record.output, format_valid: false, error: error.message, attribute_coverage: 0, title_token_f1: 0, description_token_f1: 0, unsupported_claims: [], grounded: false };
  }
  results.push(result);
  fs.appendFileSync(outputFile, JSON.stringify(result) + "\n", "utf8");
  console.log(`[${index + 1}/${records.length}] ${record.id} ${result.format_valid ? "ok" : "failed"}`);
}

const average = (key) => results.reduce((sum, item) => sum + Number(item[key] ?? 0), 0) / results.length;
const summary = {
  model_stage: "base",
  endpoint,
  test_file: path.relative(process.cwd(), inputFile),
  records: results.length,
  format_valid_rate: results.filter((item) => item.format_valid).length / results.length,
  grounded_rate: results.filter((item) => item.grounded).length / results.length,
  average_attribute_coverage: average("attribute_coverage"),
  average_title_token_f1: average("title_token_f1"),
  average_description_token_f1: average("description_token_f1"),
  created_at: new Date().toISOString(),
};
fs.writeFileSync(path.join(outputDir, "summary.json"), JSON.stringify(summary, null, 2) + "\n", "utf8");
console.log(JSON.stringify(summary, null, 2));
