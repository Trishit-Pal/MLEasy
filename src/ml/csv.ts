// Reads a CSV file that a learner uploads. Everything happens on their device.
// Rules (from the design): simple and safe. Bad rows are skipped and counted,
// big files are cut to the first 2,000 rows, and every problem gets a plain message.

import type { Point } from './linearRegression';

export const MAX_ROWS = 2000;
export const MAX_COLUMNS = 200;
export const MAX_BYTES = 5 * 1024 * 1024;
export const MAX_LABEL_CHARS = 80;

const FORMULA_PREFIX = /^[=+\-@\t\r]+/;

/** Neutralises spreadsheet formula prefixes on non-numeric text labels/headers and bounds length. */
export function sanitizeCsvLabel(raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed) return '';
  const cleaned = toNumber(trimmed) !== null ? trimmed : trimmed.replace(FORMULA_PREFIX, '').trim();
  return cleaned.slice(0, MAX_LABEL_CHARS);
}

export type CsvColumn = { name: string; kind: 'number' | 'text' };
export type CsvTable = {
  columns: CsvColumn[];
  /** Data rows (header removed), at most MAX_ROWS, each padded to one cell per column. */
  rows: string[][];
  /** How many data rows the file had before cutting. */
  totalRows: number;
  truncated: boolean;
};
export type CsvResult<T> = { ok: true; value: T } | { ok: false; message: string };

const SEPARATORS = [',', ';', '\t'];
// The digits after the point belong to the point: "\d+\.?\d*" could cut a long run of digits in two in every
// possible way before giving up, which froze the page on a cell of many digits and one letter.
const NUMBER_PATTERN = /^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$/;

const fail = (message: string): { ok: false; message: string } => ({ ok: false, message });

/** Strict number reading: "12", "-3.5", "1e3" are numbers; "1,234", "12kg" and "" are not. */
export function toNumber(cell: string): number | null {
  const text = cell.trim();
  if (!NUMBER_PATTERN.test(text)) return null;
  const value = Number(text);
  return Number.isFinite(value) ? value : null;
}

/** The separator that appears most in the first line, ignoring anything inside quotes. */
function findSeparator(text: string): string {
  const counts = new Map(SEPARATORS.map((s) => [s, 0]));
  let inQuotes = false;
  for (const ch of text) {
    if (ch === '"') inQuotes = !inQuotes;
    else if (!inQuotes && (ch === '\n' || ch === '\r')) break;
    else if (!inQuotes && counts.has(ch)) counts.set(ch, counts.get(ch)! + 1);
  }
  return SEPARATORS.reduce((best, s) => (counts.get(s)! > counts.get(best)! ? s : best));
}

/**
 * Splits text into records while keeping at most `keep` non-blank records in memory.
 * Still counts every non-blank record so truncation messages report the true file row count.
 */
function splitRecords(
  text: string,
  separator: string,
  keep: number,
): { records: string[][]; totalRecords: number; maxWidth: number } {
  const records: string[][] = [];
  let totalRecords = 0;
  let maxWidth = 0;
  let record: string[] = [];
  let cell = '';
  let inQuotes = false;
  let hasNonSpace = false;

  const retaining = () => totalRecords < keep;

  const endCell = () => {
    if (retaining()) record.push(cell);
    cell = '';
  };
  const endRecord = () => {
    if (retaining()) {
      endCell();
      const isBlankLine = record.length === 1 && (record[0] ?? '').trim() === '';
      if (!isBlankLine) {
        records.push(record);
        if (record.length > maxWidth) maxWidth = record.length;
        totalRecords++;
      }
      record = [];
    } else if (hasNonSpace) {
      totalRecords++;
    }
    hasNonSpace = false;
    cell = '';
  };

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === undefined) continue;
    if (inQuotes) {
      if (ch === '"' && text[i + 1] === '"') {
        if (retaining()) cell += '"';
        hasNonSpace = true;
        i++;
      } else if (ch === '"') inQuotes = false;
      else {
        if (retaining()) cell += ch;
        if (!hasNonSpace && ch.trim() !== '') hasNonSpace = true;
      }
    } else if (ch === '"' && (retaining() ? cell === '' : !hasNonSpace)) {
      inQuotes = true;
    } else if (ch === separator) {
      endCell();
      hasNonSpace = true;
    } else if (ch === '\n') {
      endRecord();
    } else if (ch === '\r') {
      if (text[i + 1] === '\n') i++;
      endRecord();
    } else {
      if (retaining()) cell += ch;
      if (!hasNonSpace && ch.trim() !== '') hasNonSpace = true;
    }
  }
  endRecord(); // the last line may not end with a line break
  return { records, totalRecords, maxWidth };
}

function columnNames(header: string[] | null, width: number): string[] {
  const used = new Set<string>();
  return Array.from({ length: width }, (_, i) => {
    const base = sanitizeCsvLabel(header?.[i] ?? '') || `Column ${i + 1}`;
    let name = base; // two columns with one name must stay tell-apart-able: "a", "a (2)", "a (3)"
    for (let count = 2; used.has(name); count++) name = `${base} (${count})`;
    used.add(name);
    return name;
  });
}

export function parseCsv(input: string): CsvResult<CsvTable> {
  const text = input.replace(/^﻿/, '');
  if (text.trim() === '') return fail('This file is empty.');

  const { records, totalRecords, maxWidth } = splitRecords(text, findSeparator(text), MAX_ROWS + 1);
  const firstRecord = records[0];
  if (!firstRecord) return fail('This file is empty.');
  if (maxWidth > MAX_COLUMNS) {
    return fail(`This file has ${maxWidth} columns. Keep it to at most ${MAX_COLUMNS} columns.`);
  }

  const hasHeader = firstRecord.some((cell) => toNumber(cell) === null);
  const dataRecords = hasHeader ? records.slice(1) : records.slice(0, MAX_ROWS);
  const totalRows = hasHeader ? totalRecords - 1 : totalRecords;
  if (totalRows < 2) return fail('This file needs at least 2 rows of numbers.');

  const width = firstRecord.length;
  const names = columnNames(hasHeader ? firstRecord : null, width);
  const rows = dataRecords.map((r) => Array.from({ length: width }, (_, i) => r[i] ?? ''));

  const columns: CsvColumn[] = names.map((name, i) => {
    const filled = rows.map((r) => r[i] ?? '').filter((cell) => cell.trim() !== '');
    const numeric = filled.filter((cell) => toNumber(cell) !== null).length;
    return { name, kind: filled.length > 0 && numeric > filled.length / 2 ? 'number' : 'text' };
  });

  const numberColumns = columns.filter((c) => c.kind === 'number').length;
  if (numberColumns === 0) return fail('This file has no columns with numbers. The graph needs numbers to draw.');
  if (numberColumns === 1) {
    return fail('This file has only one column with numbers. The graph needs two.');
  }

  return { ok: true, value: { columns, rows, totalRows, truncated: totalRows > MAX_ROWS } };
}

/** Builds graph points from two columns. Rows where either cell is not a number are skipped and counted. */
export function extractXY(table: CsvTable, xName: string, yName: string): CsvResult<{ points: Point[]; skipped: number }> {
  const xIndex = table.columns.findIndex((c) => c.name === xName);
  const yIndex = table.columns.findIndex((c) => c.name === yName);
  if (xIndex < 0) return fail(`The column "${xName}" is not in this file.`);
  if (yIndex < 0) return fail(`The column "${yName}" is not in this file.`);

  const points: Point[] = [];
  for (const row of table.rows) {
    const x = toNumber(row[xIndex] ?? '');
    const y = toNumber(row[yIndex] ?? '');
    if (x !== null && y !== null) points.push({ x, y });
  }
  if (points.length < 2) return fail('This file needs at least 2 rows of numbers.');

  for (const [name, pick] of [[xName, (p: Point) => p.x], [yName, (p: Point) => p.y]] as const) {
    if (points.every((p) => pick(p) === pick(points[0]))) {
      return fail(`Every value in the column "${name}" is the same, so there is nothing to learn from it. Pick another column.`);
    }
  }
  return { ok: true, value: { points, skipped: table.rows.length - points.length } };
}

const MAX_CLASSES = 4;

/**
 * Builds labelled points from two number columns and one label column (text or whole numbers).
 * Classes are numbered in the order they first appear. Rows with a bad input or an empty label are skipped and counted.
 */
export function extractClasses(
  table: CsvTable,
  x1Name: string,
  x2Name: string,
  labelName: string,
): CsvResult<{ points: (Point & { label: number })[]; classNames: string[]; skipped: number }> {
  const indexes = [x1Name, x2Name, labelName].map((name) => table.columns.findIndex((c) => c.name === name));
  const missing = indexes.findIndex((index) => index < 0);
  if (missing >= 0) return fail(`The column "${[x1Name, x2Name, labelName][missing]}" is not in this file.`);

  for (const name of [x1Name, x2Name]) {
    if (table.columns.find((c) => c.name === name)?.kind !== 'number') {
      return fail(`The column "${name}" does not hold numbers. Pick another column for this input.`);
    }
  }

  const classNames: string[] = [];
  const points: (Point & { label: number })[] = [];
  for (const row of table.rows) {
    const x = toNumber(row[indexes[0]]);
    const y = toNumber(row[indexes[1]]);
    const cell = (row[indexes[2]] ?? '').trim();
    const asNumber = toNumber(cell);
    const name = asNumber === null ? sanitizeCsvLabel(cell) : String(asNumber); // "1" and "1.0" are the same group
    if (x === null || y === null || name === '') continue;
    if (!classNames.includes(name)) classNames.push(name);
    points.push({ x, y, label: classNames.indexOf(name) });
  }

  if (classNames.length > MAX_CLASSES) {
    return fail(`The column "${labelName}" has ${classNames.length} different groups. This graph can show at most ${MAX_CLASSES}. Pick another column.`);
  }
  if (classNames.length < 2) return fail(`This file needs at least two different groups in the column "${labelName}".`);
  return { ok: true, value: { points, classNames, skipped: table.rows.length - points.length } };
}

/** A first guess of which columns to use: the first two number columns as inputs, and a text column (or else a third number column) as the label. */
export function defaultClassColumns(table: CsvTable): CsvResult<[string, string, string]> {
  const [x1, x2, third] = table.columns.filter((c) => c.kind === 'number').map((c) => c.name);
  const label = table.columns.find((c) => c.kind === 'text')?.name ?? third;
  if (!label) return fail('This file needs a third column that says which group each row belongs to.');
  return { ok: true, value: [x1, x2, label] };
}

/**
 * The three chosen columns (first input, second input, group) after the learner picks `name` for one of them.
 * If another slot held that column, the two swap. But an input must be a number column: when the swap would
 * put a text column there, the first number column that is still free is used instead.
 */
export function pickClassColumn(table: CsvTable, current: [string, string, string], slot: 0 | 1 | 2, name: string): [string, string, string] {
  const next = [...current] as [string, string, string];
  const other = next.indexOf(name);
  next[slot] = name;
  if (other < 0 || other === slot) return next;

  const numberColumns = table.columns.filter((c) => c.kind === 'number').map((c) => c.name);
  const displaced = current[slot];
  const fitsThere = other === 2 || numberColumns.includes(displaced);
  next[other] = fitsThere ? displaced : (numberColumns.find((column) => !next.includes(column)) ?? displaced);
  return next;
}
