import fs from "node:fs";
import path from "node:path";

const sourceRoot = path.resolve("sample-data");
const targetRoot = path.resolve("data/product_copywriting");
fs.mkdirSync(targetRoot, { recursive: true });

for (const split of ["train", "validation", "test"]) {
  const files = fs.readdirSync(sourceRoot, { withFileTypes: true })
    .filter((entry) => entry.isDirectory() && entry.name !== "zips")
    .map((entry) => path.join(sourceRoot, entry.name))
    .flatMap((dir) => fs.readdirSync(dir, { withFileTypes: true })
      .filter((entry) => entry.isDirectory())
      .map((entry) => path.join(dir, entry.name, `${split}.jsonl`)))
    .filter(fs.existsSync)
    .sort();
  const lines = files.flatMap((file) => fs.readFileSync(file, "utf8").split(/\r?\n/).filter(Boolean));
  fs.writeFileSync(path.join(targetRoot, `${split}.jsonl`), lines.join("\n") + "\n", "utf8");
  console.log(`${split}: ${lines.length}`);
}
