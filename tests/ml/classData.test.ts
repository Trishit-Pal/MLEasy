import { describe, expect, test } from 'vitest';
import { clipImplicitLine } from '../../src/components/plot/geometry';
import { CLASS_DATASETS, classCount, regionGrid } from '../../src/ml/classData';
import { defaultClassColumns, extractClasses, parseCsv, pickClassColumn } from '../../src/ml/csv';

describe('built-in classification datasets', () => {
  test.each(Object.entries(CLASS_DATASETS))('%s has every class, a label, and points inside the graph', (_, dataset) => {
    expect(dataset.label.length).toBeGreaterThan(3);
    expect(classCount(dataset.points)).toBe(dataset.classes);
    expect(dataset.classes).toBeGreaterThanOrEqual(2);
    for (const p of dataset.points) {
      expect(p.x >= 0 && p.x <= 10 && p.y >= 0 && p.y <= 10).toBe(true);
      expect(Number.isInteger(p.label) && p.label >= 0 && p.label < dataset.classes).toBe(true);
    }
  });

  test('the "three" dataset has three classes and the others two', () => {
    expect(CLASS_DATASETS.three.classes).toBe(3);
    expect(CLASS_DATASETS.moons.classes).toBe(2);
  });
});

describe('classCount', () => {
  test('counts the different labels that are present', () => {
    expect(classCount([])).toBe(0);
    expect(classCount([{ x: 1, y: 1, label: 1 }, { x: 2, y: 2, label: 1 }])).toBe(1);
    expect(classCount([{ x: 1, y: 1, label: 0 }, { x: 2, y: 2, label: 2 }])).toBe(2);
  });
});

describe('regionGrid', () => {
  test('asks the model at the middle of every cell; row 0 is the bottom of the graph', () => {
    const grid = regionGrid((p) => (p.y > 5 ? 1 : 0), [0, 10], [0, 10], 4);
    expect(grid).toEqual([
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [1, 1, 1, 1],
      [1, 1, 1, 1],
    ]);
  });

  test('a cell where the model has no answer gets -1', () => {
    const grid = regionGrid((p) => (p.x < 5 ? NaN : 1), [0, 10], [0, 10], 2);
    expect(grid).toEqual([[-1, 1], [-1, 1]]);
  });
});

describe('clipImplicitLine: the part of a·x + b·y + c = 0 inside the graph', () => {
  test('a vertical line', () => {
    expect(clipImplicitLine(1, 0, -3, [0, 10], [0, 10])).toEqual([{ x: 3, y: 0 }, { x: 3, y: 10 }]);
  });

  test('a sloped line is cut at the edges of the box', () => {
    const ends = clipImplicitLine(1, -1, 0, [0, 10], [2, 6])!; // y = x
    expect(ends[0]).toEqual({ x: 2, y: 2 });
    expect(ends[1]).toEqual({ x: 6, y: 6 });
  });

  test('a line that misses the box, or no line at all, gives null', () => {
    expect(clipImplicitLine(1, 0, -30, [0, 10], [0, 10])).toBeNull();
    expect(clipImplicitLine(0, 1, 5, [0, 10], [0, 10])).toBeNull();
    expect(clipImplicitLine(0, 0, 1, [0, 10], [0, 10])).toBeNull();
    expect(clipImplicitLine(NaN, 1, 1, [0, 10], [0, 10])).toBeNull();
  });
});

describe('extractClasses: two input columns and a label column from a CSV file', () => {
  const table = (text: string) => {
    const parsed = parseCsv(text);
    if (!parsed.ok) throw new Error(parsed.message);
    return parsed.value;
  };

  test('text labels are numbered in the order they first appear', () => {
    const result = extractClasses(table('a,b,kind\n1,2,cat\n3,4,dog\n5,6,cat\n'), 'a', 'b', 'kind');
    expect(result).toEqual({
      ok: true,
      value: {
        points: [{ x: 1, y: 2, label: 0 }, { x: 3, y: 4, label: 1 }, { x: 5, y: 6, label: 0 }],
        classNames: ['cat', 'dog'],
        skipped: 0,
      },
    });
  });

  test('whole-number labels work too, and rows with a bad input or an empty label are skipped and counted', () => {
    const result = extractClasses(table('a,b,y\n1,2,0\nx,4,1\n5,6,\n7,8,1\n9,1,0\n'), 'a', 'b', 'y');
    expect(result.ok && result.value.points).toHaveLength(3);
    expect(result.ok && result.value.skipped).toBe(2);
    expect(result.ok && result.value.classNames).toEqual(['0', '1']);
  });

  test('only one class, or more than four, is refused with a plain message', () => {
    const one = extractClasses(table('a,b,y\n1,2,cat\n3,4,cat\n'), 'a', 'b', 'y');
    expect(one).toEqual({ ok: false, message: expect.stringContaining('at least two') });
    const five = extractClasses(table('a,b,y\n1,2,a\n3,4,b\n5,6,c\n7,8,d\n9,1,e\n'), 'a', 'b', 'y');
    expect(five).toEqual({ ok: false, message: expect.stringContaining('4') });
  });

  test('a column that is not in the file is refused', () => {
    expect(extractClasses(table('a,b,y\n1,2,cat\n3,4,dog\n'), 'a', 'nope', 'y').ok).toBe(false);
  });
});

describe('defaultClassColumns: a first guess of the columns to use', () => {
  const table = (text: string) => {
    const parsed = parseCsv(text);
    if (!parsed.ok) throw new Error(parsed.message);
    return parsed.value;
  };

  test('the first two number columns are the inputs and the first text column is the label', () => {
    expect(defaultClassColumns(table('name,h,w,kind\nx,1,2,cat\ny,3,4,dog\n'))).toEqual({ ok: true, value: ['h', 'w', 'name'] });
    expect(defaultClassColumns(table('h,w,kind\n1,2,cat\n3,4,dog\n'))).toEqual({ ok: true, value: ['h', 'w', 'kind'] });
  });

  test('without a text column, a third number column is the label', () => {
    expect(defaultClassColumns(table('h,w,y\n1,2,0\n3,4,1\n'))).toEqual({ ok: true, value: ['h', 'w', 'y'] });
  });

  test('a file with only two columns has nothing to use as the label', () => {
    expect(defaultClassColumns(table('h,w\n1,2\n3,4\n'))).toEqual({ ok: false, message: expect.stringContaining('group') });
  });

  test('the message for a file with one number column does not name a lesson', () => {
    const parsed = parseCsv('name,h\na,1\nb,2\n');
    expect(parsed).toEqual({ ok: false, message: expect.not.stringContaining('Linear regression') });
  });
});

describe('choosing the columns of a file with groups', () => {
  const table = (text: string) => {
    const parsed = parseCsv(text);
    if (!parsed.ok) throw new Error(parsed.message);
    return parsed.value;
  };
  const pets = table('grade,height,weight,name\n0,150,40,ann\n1,160,55,bob\n0,155,48,cy\n1,170,60,di\n');

  test('picking a column that another slot holds swaps the two, when the swap gives number columns as inputs', () => {
    expect(pickClassColumn(pets, ['height', 'weight', 'grade'], 0, 'weight')).toEqual(['weight', 'height', 'grade']);
  });

  test('a text column is never moved into an input: the first free number column is used instead', () => {
    // "grade" was an input and "name" the group. Making "grade" the group must not make "name" an input.
    expect(pickClassColumn(pets, ['grade', 'height', 'name'], 2, 'grade')).toEqual(['weight', 'height', 'grade']);
  });

  test('an input column that does not hold numbers is refused with a message that names it', () => {
    const result = extractClasses(pets, 'name', 'height', 'grade');
    expect(result).toEqual({ ok: false, message: expect.stringContaining('"name"') });
    expect(result).toEqual({ ok: false, message: expect.stringContaining('numbers') });
  });

  test('the labels "1" and "1.0" are the same group', () => {
    const result = extractClasses(table('a,b,y\n1,2,1\n3,4,1.0\n5,6,0\n7,8,0.0\n'), 'a', 'b', 'y');
    expect(result.ok && result.value.classNames).toEqual(['1', '0']);
  });
});
