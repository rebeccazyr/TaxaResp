import fs from "node:fs/promises";
import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

const inputPath =
  "outputs/human_eval_dblp20/dblp20_human_evaluation.xlsx";
const scoresPath =
  "outputs/human_eval_dblp20/agent_judged_scores_1to5.json";
const outputPath =
  "outputs/human_eval_dblp20/dblp20_human_evaluation_agent_1to5_scored.xlsx";

const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(inputPath));
const annotations = workbook.worksheets.getItem("Annotations");
const instructions = workbook.worksheets.getItem("Instructions");
const scores = JSON.parse(await fs.readFile(scoresPath, "utf8"));

if (!Array.isArray(scores) || scores.length !== 100) {
  throw new Error(`Expected 100 scores, found ${scores?.length ?? "none"}`);
}

const scoreByCase = new Map(
  scores.map((row) => [`${row.task_code}\t${row.method_code}`, row]),
);
if (scoreByCase.size !== 100) {
  throw new Error(`Expected 100 unique task-method cases, found ${scoreByCase.size}`);
}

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

instructions.getRange("A4").values = [["Status"]];
instructions.getRange("B4").values = [[
  "Agent-judged pilot annotation for calibration only. Scores reflect direct reading of task semantics, responsibility plans, and pre-task evidence; they are not independent human ratings.",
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

instructions.getRange("A14:D19").values = [
  ["Dimension", "Question", "1", "2 / 3 / 4 / 5"],
  ["Region Validity", "Do the grouped task nodes form coherent responsibility regions with sensible boundaries?", "Very poor: incoherent or unusable boundaries", "2 = weak; 3 = acceptable; 4 = good; 5 = excellent"],
  ["Assignee Suitability", "Based only on pre-task records, can the assigned expert act as the primary owner?", "Very poor: evidence does not support ownership", "2 = weak; 3 = acceptable; 4 = good; 5 = excellent"],
  ["Substitute Suitability", "For non-historical owners, could the expert reasonably replace a historical team member for this work?", "Very poor substitute", "2 = weak; 3 = acceptable; 4 = good; 5 = excellent; N/A if no non-historical owner"],
  ["Responsibility Coverage", "Does the complete plan cover the task requirements with suitably assigned owners?", "Very poor: major uncovered requirements", "2 = weak; 3 = acceptable; 4 = good; 5 = excellent"],
  ["Scale", "Enter one score per task-method row in Annotations.", "", "Scores are reported directly on the 1-5 scale."],
];
instructions.getRange("B25").values = [[
  "Enter 1 to 5 in the four yellow rating columns. Substitute Suitability is N/A when no non-historical active owner exists.",
]];

annotations.getRange("I5:M5").values = [[
  "Region Validity (1-5)",
  "Assignee Suitability (1-5)",
  "Substitute Suitability (1-5 / N/A)",
  "Responsibility Coverage (1-5)",
  "Notes",
]];
annotations.getRange("I6:M105").values = scoreMatrix;
annotations.getRange("I6:I105").dataValidation = {
  rule: { type: "list", values: [1, 2, 3, 4, 5] },
};
annotations.getRange("J6:J105").dataValidation = {
  rule: { type: "list", values: [1, 2, 3, 4, 5] },
};
annotations.getRange("K6:K105").dataValidation = {
  rule: { type: "list", values: [1, 2, 3, 4, 5, "N/A"] },
};
annotations.getRange("L6:L105").dataValidation = {
  rule: { type: "list", values: [1, 2, 3, 4, 5] },
};

workbook.recalculate();

const instructionCheck = await workbook.inspect({
  kind: "table",
  sheetId: "Instructions",
  range: "A1:D27",
  include: "values,formulas",
  tableMaxRows: 27,
  tableMaxCols: 4,
  tableMaxCellChars: 180,
});
console.log(instructionCheck.ndjson);

const scoreCheck = await workbook.inspect({
  kind: "table",
  sheetId: "Annotations",
  range: "A1:M15",
  include: "values,formulas",
  tableMaxRows: 15,
  tableMaxCols: 13,
  tableMaxCellChars: 140,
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
  "/private/tmp/dblp20_agent_1to5_instructions.png",
  new Uint8Array(await instructionsPreview.arrayBuffer()),
);
const annotationsPreview = await workbook.render({
  sheetName: "Annotations",
  range: "A1:M15",
  scale: 1,
  format: "png",
});
await fs.writeFile(
  "/private/tmp/dblp20_agent_1to5_annotations_top.png",
  new Uint8Array(await annotationsPreview.arrayBuffer()),
);
const annotationsTailPreview = await workbook.render({
  sheetName: "Annotations",
  range: "A96:M105",
  scale: 1,
  format: "png",
});
await fs.writeFile(
  "/private/tmp/dblp20_agent_1to5_annotations_tail.png",
  new Uint8Array(await annotationsTailPreview.arrayBuffer()),
);

const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(outputPath);

const reopened = await SpreadsheetFile.importXlsx(await FileBlob.load(outputPath));
const reopenedSheet = reopened.worksheets.getItem("Annotations");
const reopenedValues = reopenedSheet.getRange("I6:M105").values;
const complete = reopenedValues.every((row) =>
  [row[0], row[1], row[3]].every((value) => Number.isInteger(value) && value >= 1 && value <= 5) &&
  ((Number.isInteger(row[2]) && row[2] >= 1 && row[2] <= 5) || row[2] === "N/A") &&
  typeof row[4] === "string" && row[4].length > 20,
);
if (!complete) throw new Error("Saved workbook agent-score validation failed");

const headerValues = reopenedSheet.getRange("I5:L5").values[0];
if (!headerValues.every((value) => String(value).includes("1-5"))) {
  throw new Error("Saved workbook 1-5 headers were not preserved");
}

console.log(`output=${outputPath}`);
console.log(`scored_rows=${reopenedValues.length}`);
console.log(`complete=${complete}`);
