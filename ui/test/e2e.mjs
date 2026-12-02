// End-to-end: launch the real Electron app against a throwaway dry-run workspace
// and click through init -> self-test -> round -> promote -> rollback -> consistency.
// Linux: run under xvfb-run. Needs Playwright (`npm i -g playwright` or preinstalled).
import { createRequire } from 'node:module';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const { _electron: electron } = require('playwright');
const here = path.dirname(fileURLToPath(import.meta.url));
const uiDir = path.resolve(here, '..');
const repo = path.resolve(uiDir, '..');
const shots = process.env.BST_E2E_SHOTS || fs.mkdtempSync(path.join(os.tmpdir(), 'bst-e2e-shots-'));
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'bst-e2e-'));

// Dry-run config with absolute paths and a fresh workspace.
let cfg = fs.readFileSync(path.join(repo, 'configs', 'dryrun.toml'), 'utf8');
cfg = cfg.replaceAll('"../', `"${repo.replaceAll('\\', '/')}/`)
  .replace(/^workspace = .*$/m, `workspace = "${path.join(tmp, 'ws').replaceAll('\\', '/')}"`);
const cfgPath = path.join(tmp, 'e2e.toml');
fs.writeFileSync(cfgPath, cfg);

const step = (m) => console.log(`[e2e] ${m}`);
const app = await electron.launch({
  executablePath: createRequire(path.join(uiDir, 'package.json'))('electron'), // the pinned binary
  args: [uiDir, '--no-sandbox'],
  env: {
    ...process.env,
    BST_CONSOLE_REPO: repo,
    BST_CONSOLE_CONFIG: cfgPath,
    BST_CONSOLE_PYTHON: process.env.BST_TEST_PYTHON || 'python3',
    BST_CONSOLE_AUTOCONFIRM: '1',
  },
});
let ok = false;
try {
  const page = await app.firstWindow();
  await page.setViewportSize({ width: 1360, height: 900 });
  const toast = page.locator('#toast');
  const waitToast = async (re, timeout = 120000) => {
    await page.waitForFunction((src) => {
      const t = document.getElementById('toast');
      return !t.hidden && new RegExp(src).test(t.textContent);
    }, re.source, { timeout });
    return toast.textContent();
  };

  await page.locator('#rounds').getByText('not initialised').waitFor({ timeout: 30000 });
  step('uninitialised workspace detected');
  await page.screenshot({ path: path.join(shots, '01-empty.png') });

  await page.click('button[data-cmd="init"]');
  step(await waitToast(/Workspace initialised/));

  await page.click('button[data-cmd="selftest"]');
  const st = await waitToast(/Self-test/, 300000);
  step(st);
  if (!/PASSED/.test(st)) throw new Error('self-test did not pass');

  await page.click('button[data-cmd="round"]:not([data-sweep])');
  step(await waitToast(/Round 1: hold_for_review/, 300000));
  await page.locator('.banner.dry').waitFor();
  await page.locator('.promote-box').waitFor();
  await page.screenshot({ path: path.join(shots, '02-round-held.png') });

  // Promote without a reason is refused before any confirmation.
  await page.click('.promote-btn');
  step(await waitToast(/reason/));

  await page.fill('.promote-box input', 'e2e: reviewed paired dev and regression results');
  await page.click('.promote-btn');
  step(await waitToast(/Promoted adp-r0001/));
  await page.waitForFunction(() => document.getElementById('current-model').textContent === 'adp-r0001');
  await page.screenshot({ path: path.join(shots, '03-promoted.png') });

  await page.fill('#rollback-reason', 'e2e: rollback drill');
  await page.click('#btn-rollback');
  step(await waitToast(/Rolled back adp-r0001; current is base/));
  await page.waitForFunction(() => document.getElementById('current-model').textContent === 'base');

  await page.click('button[data-cmd="consistency"]');
  step(await waitToast(/Registry consistent/));

  await page.click('#btn-reproduce');
  step(await waitToast(/reproduced exactly/));
  await page.screenshot({ path: path.join(shots, '04-rolled-back.png') });

  // Setup tab: the PC check renders a checklist with fixes.
  await page.click('[data-tab="setup"]');
  await page.click('#btn-doctor');
  await page.locator('#doctor li').nth(3).waitFor({ timeout: 60000 });
  step(`doctor: ${await page.locator('#doctor li').first().textContent()}`);
  await page.locator('.preset').first().waitFor();
  await page.screenshot({ path: path.join(shots, '05-setup.png') });

  // Try it tab: a dry-run config has no real model, and chat says so instead of pretending.
  await page.click('[data-tab="try"]');
  await page.fill('#chat-prompt', 'Write a palindrome checker.');
  await page.click('#btn-chat');
  step(await waitToast(/needs a real model/));
  await page.screenshot({ path: path.join(shots, '06-try.png') });
  ok = true;
} finally {
  await app.close();
  step(`screenshots: ${shots}`);
  fs.rmSync(tmp, { recursive: true, force: true });
}
console.log(ok ? '[e2e] PASS' : '[e2e] FAIL');
process.exit(ok ? 0 : 1);
