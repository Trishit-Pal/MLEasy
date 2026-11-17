// Runs a Python script with the project's own Python (.venv), on Windows, macOS or Linux.
// Usage: node scripts/py.mjs scripts/run_snippets.py --check
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';

const python = process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python';
if (!existsSync(python)) {
  console.error('No .venv found. Create it first:  python -m venv .venv  then  pip install -r requirements.txt');
  process.exit(1);
}
const result = spawnSync(python, process.argv.slice(2), { stdio: 'inherit' });
process.exit(result.status ?? 1);
