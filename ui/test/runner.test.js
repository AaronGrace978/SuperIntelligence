'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { buildArgv, COMMANDS, defaultPython, parseJson, runBst } = require('../bst-runner');

const S = { repoDir: '/repo', configPath: '/repo/configs/dryrun.toml', python: '' };

test('builds argv for read-only commands', () => {
  assert.deepEqual(buildArgv('status', {}, S), ['-m', 'bst', '-c', S.configPath, 'status']);
  assert.deepEqual(buildArgv('manifest', { round: 3 }, S), ['-m', 'bst', '-c', S.configPath, 'manifest', '3']);
  assert.deepEqual(buildArgv('budget', {}, {}), ['-m', 'bst', 'budget']);
});

test('round sweep flag only when exactly true', () => {
  assert.deepEqual(buildArgv('round', { sweep: true }, S).slice(-2), ['round', '--sweep']);
  assert.deepEqual(buildArgv('round', { sweep: 'yes' }, S).slice(-1), ['round']);
});

test('unknown commands are refused (no arbitrary execution)', () => {
  for (const bad of ['rm', 'promote; rm -rf /', '__proto__', 'constructor', '']) {
    assert.throws(() => buildArgv(bad, {}, S), /unknown command/);
  }
});

test('promote requires a valid model id and a one-line reason', () => {
  assert.deepEqual(buildArgv('promote', { modelId: 'adp-r0001', reason: 'reviewed paired results' }, S).slice(-4),
    ['promote', 'adp-r0001', '--reason', 'reviewed paired results']);
  assert.throws(() => buildArgv('promote', { modelId: 'adp-r0001' }, S), /reason/);
  assert.throws(() => buildArgv('promote', { modelId: 'adp-r0001', reason: 'ok' }, S), /reason/);
  assert.throws(() => buildArgv('promote', { modelId: 'adp-r0001', reason: 'line\n--force' }, S), /reason/);
  assert.throws(() => buildArgv('promote', { modelId: '--force', reason: 'looks fine to me' }, S), /model id/);
  assert.throws(() => buildArgv('promote', { modelId: '../x', reason: 'looks fine to me' }, S), /model id/);
});

test('rollback requires a reason; manifest requires a positive integer round', () => {
  assert.throws(() => buildArgv('rollback', {}, S), /reason/);
  assert.throws(() => buildArgv('manifest', { round: '1; ls' }, S), /round/);
  assert.throws(() => buildArgv('manifest', { round: 0 }, S), /round/);
});

test('no command can pass --force', () => {
  for (const [name, spec] of Object.entries(COMMANDS)) {
    let argv = [];
    try { argv = spec.build({ modelId: 'm1', reason: 'a valid reason', round: 1, sweep: true }); } catch { /* ignore */ }
    assert.ok(!argv.includes('--force'), name);
  }
});

test('promote, rollback, sealed require confirmation in the main process', () => {
  for (const name of ['promote', 'rollback', 'confirm-sealed']) assert.equal(typeof COMMANDS[name].confirm, 'function');
});

test('config is required for workspace commands', () => {
  assert.throws(() => buildArgv('status', {}, { repoDir: '/repo' }), /config/);
});

test('default python', () => {
  assert.equal(defaultPython('', 'win32'), 'python');
  assert.equal(defaultPython('', 'linux'), 'python3');
});

test('parseJson tolerates leading noise', () => {
  assert.deepEqual(parseJson('warning\n{"a": 1}'), { a: 1 });
  assert.equal(parseJson('nothing'), null);
});

test('runBst runs the real CLI (budget) against this repo', async (t) => {
  const repo = path.resolve(__dirname, '..', '..');
  const res = await runBst('budget', {}, { repoDir: repo, python: process.env.BST_TEST_PYTHON || 'python3' });
  assert.equal(res.code, 0, res.stderr);
  assert.equal(res.json.candidates_per_round, 1280);
});

test('runBst refuses a folder without bst/', async () => {
  await assert.rejects(runBst('budget', {}, { repoDir: '/nonexistent' }), /SuperIntelligence folder/);
});

test('quickstart: preset whitelist or an absolute local folder', () => {
  assert.deepEqual(buildArgv('quickstart', { preset: 'qwen2.5-coder-3b' }, {}), ['-m', 'bst', 'quickstart', 'qwen2.5-coder-3b']);
  assert.throws(() => buildArgv('quickstart', { preset: 'evil/model' }, {}), /preset/);
  const abs = path.resolve('/models/Qwen2.5-Coder-3B-Instruct');
  assert.deepEqual(buildArgv('quickstart', { localPath: abs }, {}).slice(-1), [`--local-path=${abs}`]);
  assert.throws(() => buildArgv('quickstart', { localPath: 'relative/dir' }, {}), /absolute/);
  assert.throws(() => buildArgv('quickstart', { localPath: `${abs}\n--x` }, {}), /absolute/);
});

test('chat: prompt is passed with = so it can never become a flag', () => {
  const argv = buildArgv('chat', { modelId: 'adp-r0001', prompt: '--force', compareBase: true }, S);
  assert.deepEqual(argv.slice(-4), ['chat', 'adp-r0001', '--prompt=--force', '--compare-base']);
  assert.throws(() => buildArgv('chat', { modelId: 'base', prompt: '   ' }, S), /prompt/);
  assert.throws(() => buildArgv('chat', { modelId: 'base', prompt: 'x'.repeat(4001) }, S), /prompt/);
});

test('export: needs a valid Ollama name and confirmation', () => {
  assert.deepEqual(buildArgv('export', { modelId: 'adp-r0001', ollamaName: 'workbot-muscle' }, S).slice(-4),
    ['export', 'adp-r0001', '--ollama', 'workbot-muscle']);
  for (const bad of ['Workbot', 'a b', '-x', 'x;rm', '']) {
    assert.throws(() => buildArgv('export', { modelId: 'adp-r0001', ollamaName: bad }, S), /Ollama/);
  }
  assert.equal(typeof COMMANDS.export.confirm, 'function');
});

test('doctor passes the config only when one is set', () => {
  assert.deepEqual(buildArgv('doctor', {}, {}), ['-m', 'bst', 'doctor']);
  assert.deepEqual(buildArgv('doctor', {}, S), ['-m', 'bst', '-c', S.configPath, 'doctor']);
});
