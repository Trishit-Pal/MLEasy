import { describe, expect, test } from 'vitest';
import { MAX_LABEL_CHARS, MAX_ROWS, extractXY, parseCsv, sanitizeCsvLabel, toNumber, type CsvTable } from '../../src/ml/csv';

function table(text: string): CsvTable {
  const result = parseCsv(text);
  if (!result.ok) throw new Error(`expected the file to parse, got: ${result.message}`);
  return result.value;
}

function messageOf(result: { ok: true } | { ok: false; message: string }): string {
  if (result.ok) throw new Error('expected an error message');
  return result.message;
}

describe('reading numbers', () => {
  test.each([
    ['12', 12],
    ['-3.5', -3.5],
    ['+4', 4],
    ['1e3', 1000],
    ['.5', 0.5],
    ['  7  ', 7],
  ])('"%s" is the number %d', (cell, value) => {
    expect(toNumber(cell)).toBe(value);
  });

  test.each(['', '   ', '1,234', '12kg', 'abc', 'NaN', 'Infinity', '1e999', '0x10', '1.2.3'])('"%s" is not a number', (cell) => {
    expect(toNumber(cell)).toBeNull();
  });
});

describe('reading a file', () => {
  test('comma separated with a header', () => {
    const t = table('hours,score\n1,20\n2,30\n');
    expect(t.columns).toEqual([
      { name: 'hours', kind: 'number' },
      { name: 'score', kind: 'number' },
    ]);
    expect(t.rows).toEqual([
      ['1', '20'],
      ['2', '30'],
    ]);
    expect(t.totalRows).toBe(2);
    expect(t.truncated).toBe(false);
  });

  test('semicolon separated with Windows line endings', () => {
    const t = table('a;b\r\n1;2\r\n3;4');
    expect(t.columns.map((c) => c.name)).toEqual(['a', 'b']);
    expect(t.columns.every((c) => c.kind === 'number')).toBe(true);
    expect(t.rows).toHaveLength(2);
  });

  test('tab separated', () => {
    const t = table('a\tb\n1\t2\n3\t4\n');
    expect(t.rows).toEqual([
      ['1', '2'],
      ['3', '4'],
    ]);
  });

  test('a byte-order mark at the start is ignored', () => {
    expect(table('﻿x,y\n1,2\n3,4').columns[0].name).toBe('x');
  });

  test('blank lines are ignored', () => {
    expect(table('x,y\n\n1,2\n\n\n3,4\n\n').rows).toHaveLength(2);
  });

  test('a file without a header gets column names', () => {
    const t = table('1,2\n3,4');
    expect(t.columns.map((c) => c.name)).toEqual(['Column 1', 'Column 2']);
    expect(t.rows).toHaveLength(2);
  });

  test('quoted cells can hold the separator, a quote and a line break', () => {
    const t = table('name,note,a,b\n"Smith, J","said ""hi""",1,2\n"two\nlines",x,3,4\n');
    expect(t.rows).toEqual([
      ['Smith, J', 'said "hi"', '1', '2'],
      ['two\nlines', 'x', '3', '4'],
    ]);
  });

  test('a column that is mostly text is a text column', () => {
    const t = table('city,temp,rain\nPune,30,5\nDelhi,35,2\nGoa,31,9');
    expect(t.columns).toEqual([
      { name: 'city', kind: 'text' },
      { name: 'temp', kind: 'number' },
      { name: 'rain', kind: 'number' },
    ]);
  });

  test('a number column with a few bad cells is still a number column', () => {
    const t = table('x,y\n1,2\n2,oops\n3,6\n4,8');
    expect(t.columns[1].kind).toBe('number');
  });

  test('short rows are padded with empty cells', () => {
    expect(table('x,y\n1,2\n3\n5,6').rows[1]).toEqual(['3', '']);
  });

  test('only the first 2,000 rows are kept', () => {
    const lines = ['x,y'];
    for (let i = 0; i < 2500; i++) lines.push(`${i},${i * 2}`);
    const t = table(lines.join('\n'));
    expect(t.rows).toHaveLength(MAX_ROWS);
    expect(t.totalRows).toBe(2500);
    expect(t.truncated).toBe(true);
  });

  test('a header that looks like page markup is kept as plain text', () => {
    const t = table('<img src=x onerror=alert(1)>,y\n1,2\n3,4');
    expect(t.columns[0].name).toBe('<img src=x onerror=alert(1)>');
  });
});

describe('files that cannot be used', () => {
  test.each(['', '   ', '\n\n\n', '﻿'])('an empty file (%j)', (text) => {
    expect(messageOf(parseCsv(text))).toBe('This file is empty.');
  });

  test('a header and nothing else', () => {
    expect(messageOf(parseCsv('hours,score\n'))).toBe('This file needs at least 2 rows of numbers.');
  });

  test('a header and one row', () => {
    expect(messageOf(parseCsv('hours,score\n1,2\n'))).toBe('This file needs at least 2 rows of numbers.');
  });

  test('no number columns', () => {
    expect(messageOf(parseCsv('city,country\nPune,India\nParis,France'))).toBe(
      'This file has no columns with numbers. The graph needs numbers to draw.',
    );
  });

  test('only one number column', () => {
    expect(messageOf(parseCsv('city,temp\nPune,30\nDelhi,35'))).toBe(
      'This file has only one column with numbers. The graph needs two.',
    );
  });
});

describe('picking the input and answer columns', () => {
  test('gives one point per row', () => {
    const result = extractXY(table('hours,score\n1,20\n2,30\n3,45'), 'hours', 'score');
    expect(result).toEqual({
      ok: true,
      value: { points: [{ x: 1, y: 20 }, { x: 2, y: 30 }, { x: 3, y: 45 }], skipped: 0 },
    });
  });

  test('rows with an empty or non-number cell are skipped and counted', () => {
    const result = extractXY(table('x,y\n1,2\n,4\n3,oops\n"3,5",4\n5,10\n6,12'), 'x', 'y');
    expect(result.ok && result.value.points).toEqual([{ x: 1, y: 2 }, { x: 5, y: 10 }, { x: 6, y: 12 }]);
    expect(result.ok && result.value.skipped).toBe(3);
  });

  test('fewer than 2 usable rows is an error', () => {
    expect(messageOf(extractXY(table('x,y\n1,2\n,4\n3,oops\n4,'), 'x', 'y'))).toBe(
      'This file needs at least 2 rows of numbers.',
    );
  });

  test('an input column where every value is the same is an error', () => {
    expect(messageOf(extractXY(table('x,y\n5,1\n5,2\n5,3'), 'x', 'y'))).toBe(
      'Every value in the column "x" is the same, so there is nothing to learn from it. Pick another column.',
    );
  });

  test('an answer column where every value is the same is an error', () => {
    expect(messageOf(extractXY(table('x,y\n1,7\n2,7\n3,7'), 'x', 'y'))).toBe(
      'Every value in the column "y" is the same, so there is nothing to learn from it. Pick another column.',
    );
  });

  test('an unknown column name is an error, not a crash', () => {
    expect(extractXY(table('x,y\n1,2\n3,4'), 'x', 'nope').ok).toBe(false);
  });
});

describe('files made to cause trouble', () => {
  test('a cell of 200,000 digits and one letter is read quickly as "not a number"', () => {
    const cell = '1'.repeat(200_000) + 'x';
    const start = performance.now();
    expect(toNumber(cell)).toBeNull();
    const parsed = table('a,b\n1,' + cell + '\n2,3\n4,5');
    // the old pattern tried every way to cut the digits in two: more than a minute for this cell
    expect(performance.now() - start).toBeLessThan(2000);
    expect(parsed.columns).toHaveLength(2);
  });

  test('the number pattern still reads the same cells as numbers', () => {
    expect(['12', '-3.5', '+4', '12.', '.5', '1e3', '2.5E-2'].map(toNumber)).toEqual([12, -3.5, 4, 12, 0.5, 1000, 0.025]);
    expect(['', '.', '1,234', '12kg', '1e', 'e3', '--1', '1.2.3'].map(toNumber)).toEqual(Array(8).fill(null));
  });

  test('a header that already uses the name made for a double column still gives every column its own name', () => {
    const parsed = table('a,a,a (2)\n1,2,30\n3,4,50\n5,6,70');
    const names = parsed.columns.map((column) => column.name);
    expect(new Set(names).size).toBe(3);
    expect(names.slice(0, 2)).toEqual(['a', 'a (2)']);
    const third = extractXY(parsed, names[0], names[2]);
    if (!third.ok) throw new Error(third.message);
    expect(third.value.points.map((p) => p.y)).toEqual([30, 50, 70]);
  });

  test('streams past MAX_ROWS while reporting the full row count and rejects files with more than 200 columns', () => {
    const manyRows = ['x,y', ...Array.from({ length: 2500 }, (_, i) => `${i},${i * 2}`)].join('\n');
    const parsed = table(manyRows);
    expect(parsed.rows).toHaveLength(2000);
    expect(parsed.totalRows).toBe(2500);
    expect(parsed.truncated).toBe(true);

    const headerlessMany = Array.from({ length: 2100 }, (_, i) => `${i + 1},${i + 2}`).join('\n');
    const parsedNoHeader = table(headerlessMany);
    expect(parsedNoHeader.rows).toHaveLength(2000);
    expect(parsedNoHeader.totalRows).toBe(2100);
    expect(parsedNoHeader.truncated).toBe(true);

    const tooWide = [Array.from({ length: 205 }, (_, i) => `c${i}`).join(','), Array(205).fill('1').join(','), Array(205).fill('2').join(',')].join('\n');
    expect(messageOf(parseCsv(tooWide))).toBe('This file has 205 columns. Keep it to at most 200 columns.');
  });

  test('neutralises spreadsheet formula prefixes on non-numeric labels while keeping negative numbers intact', () => {
    expect(sanitizeCsvLabel('=SUM(A1:A2)')).toBe('SUM(A1:A2)');
    expect(sanitizeCsvLabel('+cmd|foo')).toBe('cmd|foo');
    expect(sanitizeCsvLabel('@HYPERLINK("x")')).toBe('HYPERLINK("x")');
    expect(sanitizeCsvLabel('-3.5')).toBe('-3.5');
    expect(sanitizeCsvLabel('a'.repeat(MAX_LABEL_CHARS + 20)).length).toBe(MAX_LABEL_CHARS);

    const parsed = table('=evil,y\n1,2\n3,4');
    expect(parsed.columns[0].name).toBe('evil');
  });
});
