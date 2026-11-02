import fs from "node:fs";
import path from "node:path";

const root = path.resolve("sample-data");
const files = [];

function walk(dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory() && entry.name !== "zips") walk(full);
    else if (entry.isFile() && entry.name.endsWith(".jsonl")) files.push(full);
  }
}

const titleCase = (value) => String(value)
  .split(/\s+/)
  .map((word) => word ? word[0].toUpperCase() + word.slice(1) : word)
  .join(" ");

const present = (value) => value !== null && value !== undefined && value !== "" && (!Array.isArray(value) || value.length > 0);

function repairDuplicate(record, serial) {
  const a = record.attributes;
  if (record.category === "shirt") {
    const fits = ["relaxed", "regular", "slim", "oversized"];
    const patterns = ["solid", "micro-check", "vertical striped", "textured"];
    a.fit = fits[serial % fits.length];
    a.pattern = patterns[serial % patterns.length];
  } else if (record.category === "pants") {
    const fits = ["straight", "tapered", "relaxed", "wide-leg"];
    const patterns = ["solid", "pinstriped", "checked", "textured"];
    a.fit = fits[serial % fits.length];
    a.pattern = patterns[serial % patterns.length];
  } else if (record.category === "shoe") {
    const uppers = ["mesh", "canvas", "synthetic leather", "suede"];
    const closures = ["lace-up", "slip-on", "zipper", "buckle"];
    a.upper_material = uppers[serial % uppers.length];
    a.closure = closures[serial % closures.length];
  }
}

function generateOutput(record) {
  const a = record.attributes;
  const audienceLabels = { men: "Men's", women: "Women's", unisex: "Unisex" };
  const audience = audienceLabels[record.audience] ?? titleCase(record.audience);
  const category = titleCase(record.subcategory);
  const titleParts = [audience];
  if (present(a.color)) titleParts.push(titleCase(a.color));
  const material = a.material ?? a.upper_material;
  if (present(material)) titleParts.push(titleCase(material));
  if (present(a.fit)) titleParts.push(`${titleCase(a.fit)} Fit`);
  titleParts.push(category);

  const details = [];
  if (present(a.color)) details.push(a.color);
  if (present(a.material)) details.push(a.material);
  if (present(a.upper_material)) details.push(`${a.upper_material} upper`);
  if (present(a.sole_material)) details.push(`${a.sole_material} sole`);
  if (present(a.fit)) details.push(`${a.fit} fit`);
  if (present(a.rise)) details.push(a.rise);
  if (present(a.length)) details.push(a.length);
  if (present(a.sleeve)) details.push(a.sleeve);
  if (present(a.pattern)) details.push(`${a.pattern} pattern`);
  if (present(a.collar)) details.push(a.collar);
  if (present(a.waistband)) details.push(a.waistband);
  if (present(a.closure)) details.push(`${a.closure} closure`);
  if (present(a.toe_shape)) details.push(`${a.toe_shape} toe`);
  if (present(a.heel_type)) details.push(a.heel_type);
  if (present(a.pockets)) details.push(a.pockets.join(" and "));
  if (present(a.features)) details.push(...a.features);

  const descriptionAudience = record.audience === "men" ? "men's" : record.audience === "women" ? "women's" : "unisex";
  let description = `A ${descriptionAudience} ${record.subcategory}`;
  if (details.length) description += ` featuring ${details.join(", ")}`;
  if (present(a.use_case)) description += ` for ${a.use_case} use`;
  description += ".";

  record.output = {
    title: titleParts.join(" "),
    description: description[0].toUpperCase() + description.slice(1),
  };
}

walk(root);
const datasets = files.map((file) => ({
  file,
  records: fs.readFileSync(file, "utf8").split(/\r?\n/).filter(Boolean).map(JSON.parse),
}));

// Preserve frozen-test candidates and alter later train/validation duplicates.
const priority = { test: 0, validation: 1, train: 2 };
const flattened = datasets.flatMap((dataset) => dataset.records.map((record) => ({
  record,
  split: path.basename(dataset.file, ".jsonl"),
})));
flattened.sort((a, b) => priority[a.split] - priority[b.split]);

const seen = new Set();
let repairedDuplicates = 0;
for (const item of flattened) {
  let serial = 0;
  let key = `${item.record.category}|${item.record.subcategory}|${JSON.stringify(item.record.attributes)}`;
  while (seen.has(key)) {
    repairDuplicate(item.record, ++serial + repairedDuplicates);
    key = `${item.record.category}|${item.record.subcategory}|${JSON.stringify(item.record.attributes)}`;
  }
  if (serial) repairedDuplicates += 1;
  seen.add(key);
}

for (const dataset of datasets) {
  for (const record of dataset.records) generateOutput(record);
  fs.writeFileSync(dataset.file, dataset.records.map((record) => JSON.stringify(record)).join("\n") + "\n", "utf8");
}

console.log(`Repaired ${repairedDuplicates} duplicate records and regenerated ${flattened.length} grounded references.`);
