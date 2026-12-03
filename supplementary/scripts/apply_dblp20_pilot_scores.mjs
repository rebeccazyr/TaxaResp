import fs from "node:fs/promises";
import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

const inputPath =
  "outputs/human_eval_dblp20/dblp20_human_evaluation.xlsx";
const scoresPath = "outputs/human_eval_dblp20/pilot_scores.json";
const outputPath =
  "outputs/human_eval_dblp20/dblp20_human_evaluation_ai_pilot_scored.xlsx";

const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(inputPath));
const annotations = workbook.worksheets.getItem("Annotations");
const instructions = workbook.worksheets.getItem("Instructions");
const payload = JSON.parse(await fs.readFile(scoresPath, "utf8"));

if (!Array.isArray(payload.scores) || payload.scores.length !== 100) {
  throw new Error(`Expected 100 scores, found ${payload.scores?.length ?? "none"}`);
}

const scoreByCase = new Map(
  payload.scores.map((row) => [`${row.task_code}\t${row.method_code}`, row]),
);
const caseRows = annotations.getRange("A6:M105").values;
const scoreMatrix = caseRows.map((row) => {
  const key = `${row[0]}\t${row[2]}`;
  const score = scoreByCase.get(key);
  if (!score) throw new Error(`Missing score for ${key}`);
  return [
    score.region_validity,
    score.assignee_suitability,
    score.substitute_suitability,
    score.responsibility_coverage,
    score.notes,
  ];
});

annotations.getRange("I6:M105").values = scoreMatrix;
instructions.getRange("A4").values = [["Status"]];
instructions.getRange("B4").values = [[
  "AI-assisted pilot annotation for calibration only. Do not report these scores as independent human ratings.",
]];
instructions.getRange("A4").format.font = {
  name: "Arial",
  size: 9,
  bold: true,
  color: "#9C5700",
};
instructions.getRange("B4:D4").format.font = {
  name: "Arial",
  size: 9,
  italic: true,
  color: "#9C5700",
};
instructions.getRange("A4:D4").format.wrapText = false;
instructions.getRange("A4:D4").format.rowHeight = 20;

workbook.recalculate();

const scoreCheck = await workbook.inspect({
  kind: "table",
  sheetId: "Annotations",
  range: "A1:M15",
  include: "values,formulas",
  tableMaxRows: 15,
  tableMaxCols: 13,
  tableMaxCellChars: 160,
});
console.log(scoreCheck.ndjson);

const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",
  options: { useRegex: true, maxResults: 300 },
  summary: "final formula error scan",
});
console.log(errors.ndjson);

const instructionsPreview = await workbook.render({
  sheetName: "Instructions",
  range: "A1:D27",
  scale: 2,
  format: "png",
});
await fs.writeFile(
  "/private/tmp/dblp20_pilot_instructions.png",
  new Uint8Array(await instructionsPreview.arrayBuffer()),
);
const annotationsPreview = await workbook.render({
  sheetName: "Annotations",
  range: "A1:M15",
  scale: 1,
  format: "png",
});
await fs.writeFile(
  "/private/tmp/dblp20_pilot_annotations.png",
  new Uint8Array(await annotationsPreview.arrayBuffer()),
);

const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(outputPath);

const reopened = await SpreadsheetFile.importXlsx(await FileBlob.load(outputPath));
const reopenedValues = reopened.worksheets
  .getItem("Annotations")
  .getRange("I6:M105").values;
const complete = reopenedValues.every((row) =>
  [row[0], row[1], row[3]].every((value) => [0, 1, 2].includes(value)) &&
  ([0, 1, 2].includes(row[2]) || row[2] === "N/A") &&
  typeof row[4] === "string" && row[4].startsWith("Pilot:"),
);
if (!complete) throw new Error("Saved workbook pilot-score validation failed");
console.log(`output=${outputPath}`);
console.log(`scored_rows=${reopenedValues.length}`);
console.log(`complete=${complete}`);
