import { describe, expect, test } from 'vitest';
import { urlsOf, versionOf } from '../../src/offline/fileList';

describe('urlsOf turns the files of the build into the addresses of the site', () => {
  test('pages become folder addresses, other files keep their name, the list is sorted, and sw.js, _headers, 404.html, robots.txt and sitemap.xml are left out', () => {
    const files = ['index.html', 'topics/a/b/index.html', '_astro/x.js', 'downloads/customers.csv', 'sw.js', '_headers', '404.html', 'robots.txt', 'sitemap.xml'];
    expect(urlsOf(files)).toEqual(['/', '/_astro/x.js', '/downloads/customers.csv', '/topics/a/b/']);
  });

  test.each(['_astro/a#b.js', 'downloads/what?.csv', 'fallback/100%.png'])('a file the worker cannot save stops the build and is named (%s)', (file) => {
    // the browser would ask for another address (#, ? and % change what the address means), and saving would fail on every visit
    expect(() => urlsOf(['index.html', file])).toThrow(file);
  });

  test('spaces and letters outside ASCII are accepted', () => {
    expect(urlsOf(['downloads/my data.csv', 'fallback/café.png'])).toEqual(['/downloads/my data.csv', '/fallback/café.png']);
  });

  test('Windows separators give the same address as forward slashes', () => {
    expect(urlsOf(['topics\\a\\index.html', '_astro\\x.js'])).toEqual(urlsOf(['topics/a/index.html', '_astro/x.js']));
    expect(urlsOf(['topics\\a\\index.html'])).toEqual(['/topics/a/']);
  });
});

describe('versionOf gives a short name that changes when any file changes', () => {
  const bytes = (text: string) => new TextEncoder().encode(text);
  const files = [
    { path: 'index.html', bytes: bytes('<h1>Home</h1>') },
    { path: '_astro/x.js', bytes: bytes('let x = 1;') },
  ];

  test('the same files give the same 12 hex characters', () => {
    expect(versionOf(files)).toMatch(/^[0-9a-f]{12}$/);
    expect(versionOf(files)).toBe(versionOf(files.map((f) => ({ path: f.path, bytes: f.bytes.slice() }))));
  });

  test('the order of the files does not matter', () => {
    expect(versionOf([...files].reverse())).toBe(versionOf(files));
  });

  test('one changed byte gives another version', () => {
    const changed = [files[0], { path: '_astro/x.js', bytes: bytes('let x = 2;') }];
    expect(versionOf(changed)).not.toBe(versionOf(files));
  });

  test('a renamed file gives another version', () => {
    const renamed = [files[0], { path: '_astro/y.js', bytes: files[1].bytes }];
    expect(versionOf(renamed)).not.toBe(versionOf(files));
  });
});
