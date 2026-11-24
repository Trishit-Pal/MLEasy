import { createElement, Fragment } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, test } from 'vitest';
import { ConfusionTable } from '../../src/components/plot/ConfusionTable';
import { MetricTile } from '../../src/components/plot/MetricTile';

describe('MetricTile: one number with its name and what it means', () => {
  test('gives the same markup the metrics and full-project playgrounds wrote by hand', () => {
    const html = renderToStaticMarkup(createElement(MetricTile, { name: 'Recall', value: '0.714', meaning: 'share of all answers that are right' }));
    expect(html).toBe(
      '<div class="metric-tile"><span class="metric-name">Recall</span><span class="metric-value">0.714</span>' +
        '<span class="metric-meaning">share of all answers that are right</span></div>',
    );
  });
});

describe('ConfusionTable: the 2 x 2 table of right and wrong answers', () => {
  const table = { tp: 55, fn: 73, fp: 22, tn: 350 };

  test('true positives and false negatives in the first row, false positives and true negatives in the second', () => {
    const html = renderToStaticMarkup(
      createElement(ConfusionTable, {
        caption: 'Confusion matrix: how the 40 examples were sorted',
        columnLabels: ['Model said "yes"', 'Model said "no"'],
        rowLabels: ['Really "yes"', 'Really "no"'],
        table,
      }),
    );
    expect(html).toBe(
      '<div class="table-scroll"><table class="confusion-table"><caption>Confusion matrix: how the 40 examples were sorted</caption>' +
        '<thead><tr><td></td><th scope="col">Model said &quot;yes&quot;</th><th scope="col">Model said &quot;no&quot;</th></tr></thead>' +
        '<tbody><tr><th scope="row">Really &quot;yes&quot;</th><td class="is-right"><strong>55</strong> true positives</td>' +
        '<td class="is-wrong"><strong>73</strong> false negatives</td></tr>' +
        '<tr><th scope="row">Really &quot;no&quot;</th><td class="is-wrong"><strong>22</strong> false positives</td>' +
        '<td class="is-right"><strong>350</strong> true negatives</td></tr></tbody></table></div>',
    );
  });

  test('the caption can hold a number, as in the full-project lesson', () => {
    const caption = createElement(Fragment, null, 'Confusion matrix: how the ', 500, ' test customers were sorted');
    const html = renderToStaticMarkup(createElement(ConfusionTable, { caption, columnLabels: ['Model said "leaves"', 'Model said "stays"'], rowLabels: ['Really left', 'Really stayed'], table }));
    expect(html).toContain('<caption>Confusion matrix: how the 500 test customers were sorted</caption>');
    expect(html).toContain('<th scope="col">Model said &quot;leaves&quot;</th><th scope="col">Model said &quot;stays&quot;</th>');
    expect(html).toContain('<th scope="row">Really stayed</th>');
  });
});
