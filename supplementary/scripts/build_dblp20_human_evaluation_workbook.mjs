import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { FileBlob, SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const outputDir = path.join(repo, "outputs/human_eval_dblp20");
const inputPath = path.join(outputDir, "annotation_data.json");
const outputPath = path.join(outputDir, "dblp20_human_evaluation.xlsx");
const previewDir = path.join(outputDir, "previews");

const data = JSON.parse(await fs.readFile(inputPath, "utf8"));
const workbook = Workbook.create();
const instructions = workbook.worksheets.add("Instructions");
const tasks = workbook.worksheets.add("Tasks");
const annotations = workbook.worksheets.add("Annotations");
const boundaries = workbook.worksheets.add("Boundary Labels");

const font = "Arial";
const navy = "#1F4E78";
const blue = "#D9EAF7";
const lightBlue = "#EAF3F8";
const inputYellow = "#FFF2CC";
const lightGray = "#F2F2F2";
const border = "#C9D3DD";
const darkText = "#1F2937";

for (const sheet of [instructions, tasks, annotations, boundaries]) {
  sheet.showGridLines = false;
  sheet.getRange("A1:Z400").format.font = { name: font, size: 10, color: darkText };
}

function styleTitle(sheet, title, subtitle, lastColumn) {
  sheet.getRange("A2").values = [[title]];
  sheet.getRange("A2").format.font = { name: font, size: 15, bold: true, color: navy };
  sheet.getRange("A3").values = [[subtitle]];
  sheet.getRange("A3").format.font = {
    name: font,
    size: 10,
    italic: true,
    color: "#52606D",
  };
  sheet.getRange("A3").format.wrapText = false;
  sheet.getRange("A2").format.rowHeight = 24;
  sheet.getRange("A3").format.rowHeight = 24;
  sheet.getRange(`A4:${lastColumn}4`).format.borders = {
    bottom: { style: "thin", color: navy },
  };
}

function styleHeader(range) {
  range.format = {
    fill: navy,
    font: { name: font, size: 10, bold: true, color: "#FFFFFF" },
    horizontalAlignment: "center",
    verticalAlignment: "center",
    wrapText: true,
    borders: {
      insideVertical: { style: "thin", color: "#FFFFFF" },
      bottom: { style: "medium", color: navy },
    },
  };
  range.format.rowHeight = 34;
}

function writeMatrix(sheet, startRow, startCol, rows) {
  if (!rows.length) return;
  sheet.getRangeByIndexes(startRow, startCol, rows.length, rows[0].length).values = rows;
}

// Instructions
styleTitle(
  instructions,
  "DBLP 20-Task Blinded Human Evaluation",
  "Original-paper candidate pool; 20 tasks sampled before looking at method scores; Method A-E is reshuffled for every task.",
  "F",
);
instructions.getRange("A6:B12").values = [
  ["Protocol item", "Value"],
  ["Dataset", data.protocol.dataset],
  ["Candidate pool", data.protocol.candidate_pool],
  ["Sample", `${data.protocol.sample_size} tasks from ${data.protocol.eligible_common_success_tasks} common successful outputs`],
  ["Sampling", data.protocol.sampling],
  ["Method blinding", data.protocol.method_blinding],
  ["Evidence", data.protocol.evidence],
];
styleHeader(instructions.getRange("A6:B6"));
instructions.getRange("A7:A12").format = {
  fill: lightBlue,
  font: { name: font, bold: true, color: darkText },
  verticalAlignment: "top",
};
instructions.getRange("B7:B12").format.wrapText = true;
instructions.getRange("A6:B12").format.borders = {
  insideHorizontal: { style: "thin", color: border },
  bottom: { style: "thin", color: border },
};

instructions.getRange("A14:D19").values = [
  ["Dimension", "Question", "0", "1 / 2"],
  ["Region Validity", "Do the grouped task nodes form coherent responsibility regions with sensible boundaries?", "Incoherent", "1 = partly coherent; 2 = coherent"],
  ["Assignee Suitability", "Based only on pre-task records, can the assigned expert act as the primary owner?", "Unsuitable", "1 = partly suitable; 2 = suitable"],
  ["Substitute Suitability", "For non-historical owners, could the expert reasonably replace a historical team member for this work?", "Not substitutable", "1 = borderline; 2 = reasonable substitute; N/A if no non-historical owner"],
  ["Responsibility Coverage", "Does the complete plan cover the task requirements with suitably assigned owners?", "Major gaps", "1 = partial coverage; 2 = full coverage"],
  ["Scale", "Enter one score per task-method row in Annotations.", "", "All reported scores can later be normalized to 0-100."],
];
styleHeader(instructions.getRange("A14:D14"));
instructions.getRange("A15:A19").format = {
  fill: blue,
  font: { name: font, bold: true, color: darkText },
  verticalAlignment: "top",
};
instructions.getRange("A15:D19").format.wrapText = true;
instructions.getRange("A14:D19").format.borders = {
  insideHorizontal: { style: "thin", color: border },
  bottom: { style: "thin", color: border },
};

instructions.getRange("A21:B27").values = [
  ["Recommended order", "Action"],
  [1, "Read the task abstract and task tree in Tasks."],
  [2, "Optional but stronger: label independent tree boundaries in Boundary Labels before viewing predictions."],
  [3, "In Annotations, read each anonymous responsibility plan and its owner evidence."],
  [4, "Enter 0, 1, or 2 in the four yellow rating columns. Substitute Suitability is N/A when no non-historical active owner exists."],
  [5, "Do not open method_unblinding_key.tsv or expert_unblinding_key.tsv until every rating is complete."],
  [6, "Use Notes for the main reason behind low or uncertain ratings."],
];
styleHeader(instructions.getRange("A21:B21"));
instructions.getRange("A22:A27").format = {
  fill: lightGray,
  font: { name: font, bold: true, color: darkText },
  horizontalAlignment: "center",
};
instructions.getRange("B22:B27").format.wrapText = true;
instructions.getRange("A21:B27").format.borders = {
  insideHorizontal: { style: "thin", color: border },
  bottom: { style: "thin", color: border },
};
instructions.getRange("A1:F30").format.verticalAlignment = "top";
instructions.getRange("A:A").format.columnWidth = 25;
instructions.getRange("B:B").format.columnWidth = 92;
instructions.getRange("C:C").format.columnWidth = 20;
instructions.getRange("D:D").format.columnWidth = 44;
instructions.freezePanes.freezeRows(4);
instructions.tabColor = navy;

// Tasks
styleTitle(
  tasks,
  "Task Context and Historical-Team Evidence",
  "Use Task codes to look up context while rating. Expert codes are anonymous and remain stable only within the same task.",
  "L",
);
const taskHeaders = [
  "Task",
  "Tree quartile",
  "Paper ID",
  "Year",
  "Historical team size",
  "Task nodes",
  "Title",
  "Venue",
  "Abstract",
  "Task tree and role descriptions",
  "Historical team codes",
  "Historical-team pre-task evidence",
];
writeMatrix(tasks, 4, 0, [taskHeaders]);
styleHeader(tasks.getRange("A5:L5"));
const taskRows = data.tasks.map((row) => [
  row.task_code,
  `Q${row.sampling_quartile}`,
  row.paper_id,
  row.year,
  row.team_size,
  row.node_count,
  row.title,
  row.venue,
  row.abstract,
  row.tree_text,
  row.historical_team_codes,
  row.historical_team_evidence,
]);
writeMatrix(tasks, 5, 0, taskRows);
tasks.getRange(`A6:L${5 + taskRows.length}`).format.verticalAlignment = "top";
tasks.getRange(`G6:L${5 + taskRows.length}`).format.wrapText = true;
tasks.getRange(`A6:F${5 + taskRows.length}`).format.horizontalAlignment = "center";
tasks.getRange(`A6:L${5 + taskRows.length}`).format.borders = {
  bottom: { style: "thin", color: border },
};
tasks.getRange(`A6:L${5 + taskRows.length}`).format.rowHeight = 180;
tasks.getRange(`C6:C${5 + taskRows.length}`).format.numberFormat = "@";
const taskWidths = [10, 12, 16, 8, 16, 11, 34, 24, 58, 78, 26, 78];
taskWidths.forEach((width, index) => {
  tasks.getRangeByIndexes(0, index, 5 + taskRows.length, 1).format.columnWidth = width;
});
tasks.freezePanes.freezeRows(5);
tasks.freezePanes.freezeColumns(1);
tasks.tables.add(`A5:L${5 + taskRows.length}`, true, "TasksTable").style = "TableStyleMedium2";
tasks.tabColor = "#5B9BD5";

// Annotations
styleTitle(
  annotations,
  "Blinded Method Annotations",
  "One row is one task-method case. Read the task context in Tasks, then score the four yellow cells. Method A-E changes meaning across tasks.",
  "M",
);
const annotationHeaders = [
  "Task",
  "Title",
  "Method code",
  "Regions",
  "Active owners",
  "Non-historical active owners",
  "Responsibility plan",
  "Assigned-owner pre-task evidence",
  "Region Validity (0-2)",
  "Assignee Suitability (0-2)",
  "Substitute Suitability (0-2 / N/A)",
  "Responsibility Coverage (0-2)",
  "Notes",
];
writeMatrix(annotations, 4, 0, [annotationHeaders]);
styleHeader(annotations.getRange("A5:M5"));
const annotationRows = data.annotations.map((row) => [
  row.task_code,
  row.title,
  row.method_code,
  row.region_count,
  row.active_owner_count,
  row.non_gt_active_owner_count,
  row.responsibility_plan,
  row.owner_evidence,
  row.region_validity,
  row.assignee_suitability,
  row.substitute_suitability,
  row.responsibility_coverage,
  row.notes,
]);
writeMatrix(annotations, 5, 0, annotationRows);
const annotationLastRow = 5 + annotationRows.length;
annotations.getRange(`A6:M${annotationLastRow}`).format.verticalAlignment = "top";
annotations.getRange(`B6:B${annotationLastRow}`).format.wrapText = true;
annotations.getRange(`G6:H${annotationLastRow}`).format.wrapText = true;
annotations.getRange(`M6:M${annotationLastRow}`).format.wrapText = true;
annotations.getRange(`A6:F${annotationLastRow}`).format.horizontalAlignment = "center";
annotations.getRange(`I6:L${annotationLastRow}`).format = {
  fill: inputYellow,
  font: { name: font, size: 10, color: darkText },
  horizontalAlignment: "center",
  verticalAlignment: "center",
  borders: { preset: "outside", style: "thin", color: "#D6B656" },
};
annotations.getRange(`I6:I${annotationLastRow}`).dataValidation = {
  rule: { type: "list", values: [0, 1, 2] },
};
annotations.getRange(`J6:J${annotationLastRow}`).dataValidation = {
  rule: { type: "list", values: [0, 1, 2] },
};
annotations.getRange(`K6:K${annotationLastRow}`).dataValidation = {
  rule: { type: "list", values: [0, 1, 2, "N/A"] },
};
annotations.getRange(`L6:L${annotationLastRow}`).dataValidation = {
  rule: { type: "list", values: [0, 1, 2] },
};
annotations.getRange(`A6:M${annotationLastRow}`).format.borders = {
  bottom: { style: "thin", color: border },
};
annotations.getRange(`A6:M${annotationLastRow}`).format.rowHeight = 190;
const annotationWidths = [10, 34, 13, 9, 12, 20, 66, 82, 18, 21, 24, 23, 35];
annotationWidths.forEach((width, index) => {
  annotations.getRangeByIndexes(0, index, annotationLastRow, 1).format.columnWidth = width;
});
annotations.freezePanes.freezeRows(5);
annotations.freezePanes.freezeColumns(3);
annotations.tables.add(`A5:M${annotationLastRow}`, true, "AnnotationsTable").style = "TableStyleMedium2";
annotations.tabColor = "#70AD47";

// Optional independent boundaries
styleTitle(
  boundaries,
  "Optional Independent Boundary Labels",
  "Complete this sheet before viewing method plans. Enter 1 when the edge from Parent to Node should be cut; enter 0 when both nodes belong in the same responsibility region.",
  "H",
);
const boundaryHeaders = [
  "Task",
  "Node",
  "Parent",
  "Node name",
  "Role description",
  "Direct task node?",
  "Cut from parent? (0/1)",
  "Notes",
];
writeMatrix(boundaries, 4, 0, [boundaryHeaders]);
styleHeader(boundaries.getRange("A5:H5"));
const boundaryRows = data.boundaries.map((row) => [
  row.task_code,
  row.node_code,
  row.parent_code,
  row.node_name,
  row.role_description,
  row.is_direct,
  row.human_cut_from_parent,
  row.notes,
]);
writeMatrix(boundaries, 5, 0, boundaryRows);
const boundaryLastRow = 5 + boundaryRows.length;
boundaries.getRange(`A6:H${boundaryLastRow}`).format.verticalAlignment = "top";
boundaries.getRange(`D6:H${boundaryLastRow}`).format.wrapText = true;
boundaries.getRange(`A6:C${boundaryLastRow}`).format.horizontalAlignment = "center";
boundaries.getRange(`F6:G${boundaryLastRow}`).format.horizontalAlignment = "center";
boundaries.getRange(`G6:G${boundaryLastRow}`).format = {
  fill: inputYellow,
  font: { name: font, size: 10, color: darkText },
  horizontalAlignment: "center",
  verticalAlignment: "center",
  borders: { preset: "outside", style: "thin", color: "#D6B656" },
};
boundaries.getRange(`G6:G${boundaryLastRow}`).dataValidation = {
  rule: { type: "list", values: [0, 1] },
};
boundaries.getRange(`A6:H${boundaryLastRow}`).format.borders = {
  bottom: { style: "thin", color: border },
};
boundaries.getRange(`A6:H${boundaryLastRow}`).format.rowHeight = 62;
const boundaryWidths = [10, 9, 9, 30, 72, 16, 20, 34];
boundaryWidths.forEach((width, index) => {
  boundaries.getRangeByIndexes(0, index, boundaryLastRow, 1).format.columnWidth = width;
});
boundaries.freezePanes.freezeRows(5);
boundaries.freezePanes.freezeColumns(3);
boundaries.tables.add(`A5:H${boundaryLastRow}`, true, "BoundariesTable").style = "TableStyleMedium2";
boundaries.tabColor = "#A5A5A5";

workbook.recalculate();

await fs.mkdir(previewDir, { recursive: true });
const previews = [
  ["Instructions", "A1:F28", "instructions.png"],
  ["Tasks", "A1:L8", "tasks.png"],
  ["Annotations", "A1:M8", "annotations.png"],
  ["Boundary Labels", "A1:H12", "boundary_labels.png"],
];
for (const [sheetName, range, fileName] of previews) {
  const preview = await workbook.render({ sheetName, range, scale: 1, format: "png" });
  await fs.writeFile(path.join(previewDir, fileName), new Uint8Array(await preview.arrayBuffer()));
}

const instructionCheck = await workbook.inspect({
  kind: "table",
  range: "Instructions!A1:D27",
  include: "values,formulas",
  tableMaxRows: 30,
  tableMaxCols: 6,
  maxChars: 8000,
});
console.log(instructionCheck.ndjson);
const annotationCheck = await workbook.inspect({
  kind: "table",
  range: "Annotations!A1:M8",
  include: "values,formulas",
  tableMaxRows: 8,
  tableMaxCols: 13,
  tableMaxCellChars: 120,
  maxChars: 10000,
});
console.log(annotationCheck.ndjson);
const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",
  options: { useRegex: true, maxResults: 300 },
  summary: "final formula error scan",
});
console.log(errors.ndjson);

const blob = await SpreadsheetFile.exportXlsx(workbook);
await blob.save(outputPath);

const saved = await SpreadsheetFile.importXlsx(await FileBlob.load(outputPath));
const savedCheck = await saved.inspect({
  kind: "sheet,table",
  maxChars: 8000,
  tableMaxRows: 3,
  tableMaxCols: 6,
});
console.log(savedCheck.ndjson);
console.log(`output=${outputPath}`);
