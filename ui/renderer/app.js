'use strict';
/* global bst */
// All data from the registry/manifests is rendered with textContent, never innerHTML.

const $ = (id) => document.getElementById(id);
const state = { status: null, selectedRound: null, busy: false, preset: 'qwen2.5-coder-3b', tab: null };

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === 'class') node.className = v;
    else if (k === 'text') node.textContent = v;
    else if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? '' : String(v));
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

const short = (h) => (typeof h === 'string' && h.length > 16 ? `${h.slice(0, 12)}…` : String(h ?? '—'));
const pct = (x) => `${(100 * x).toFixed(1)}%`;

let toastTimer = null;
function toast(msg, isError = false) {
  const t = $('toast');
  t.textContent = msg;
  t.className = isError ? 'toast error' : 'toast';
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, isError ? 9000 : 4000);
}

function log(stream, line) {
  const pre = $('log');
  pre.append(el('span', { class: stream, text: `${line}\n` }));
  pre.scrollTop = pre.scrollHeight;
}

function setBusy(on) {
  state.busy = on;
  $('busy').hidden = !on;
  for (const b of document.querySelectorAll('[data-cmd], #btn-rollback, #btn-reproduce, #btn-sealed, .promote-btn, #btn-quickstart, #btn-local-model, #btn-chat, #btn-export')) {
    b.disabled = on;
  }
}

async function run(command, args = {}, { quiet = false } = {}) {
  const mutating = !['status', 'manifest', 'budget', 'consistency', 'check-splits', 'doctor', 'presets'].includes(command);
  if (mutating) setBusy(true);
  try {
    const res = await bst.run(command, args);
    if (res.cancelled) return null;
    if (res.code !== 0) {
      const msg = (res.stderr || '').trim().split('\n').slice(-3).join('\n') || `exit ${res.code}`;
      if (!quiet) toast(`${command} failed:\n${msg}`, true);
      return { ...res, failed: true };
    }
    return res;
  } catch (err) {
    const msg = String(err.message || err).replace(/^Error invoking remote method '[^']+': (Error: )?/, '');
    if (!quiet) toast(msg, true);
    return null;
  } finally {
    if (mutating) setBusy(false);
  }
}

/* ---------- settings ---------- */
async function loadSettings() {
  const s = await bst.settings();
  $('set-repo').textContent = s.repoDir || 'not set';
  $('set-repo').title = s.repoDir || '';
  $('set-config').textContent = s.configPath || 'not set';
  $('set-config').title = s.configPath || '';
  $('set-python').textContent = s.effectivePython;
  $('set-python').title = s.python ? 'chosen interpreter' : 'auto: repo .venv, else PATH';
  $('versions').textContent = `v${s.versions.app} · Electron ${s.versions.electron}`;
  return s;
}

/* ---------- tabs ---------- */
function showTab(name) {
  state.tab = name;
  for (const b of document.querySelectorAll('[data-tab]')) b.setAttribute('aria-selected', String(b.dataset.tab === name));
  for (const t of document.querySelectorAll('.tab')) t.hidden = t.id !== `tab-${name}`;
}

/* ---------- status ---------- */
async function refresh() {
  const s = await loadSettings();
  if (!state.tab) showTab(s.configPath ? 'review' : 'setup');
  if (!s.repoDir || !s.configPath) {
    renderEmpty('Choose your SuperIntelligence folder and a config (for a first look: configs/dryrun.toml, or configs/dryrun_docker.toml on Windows), then Init workspace.');
    return;
  }
  const res = await run('status', {}, { quiet: true });
  if (!res || res.failed || !res.json) {
    const hint = res && res.stderr && res.stderr.includes('not initialised')
      ? 'This workspace is not initialised yet. Click Init workspace.'
      : 'Could not read status. Check the log below (is bst installed for this Python?).';
    renderEmpty(hint);
    return;
  }
  state.status = res.json;
  renderStatus();
}

function renderEmpty(msg) {
  state.status = null;
  $('current-model').textContent = '—';
  $('stack').replaceChildren();
  $('models').replaceChildren();
  $('rounds').replaceChildren(el('p', { class: 'muted', text: msg }));
  $('detail').replaceChildren(el('p', { class: 'muted', text: 'Select a round to review it.' }));
}

function renderStatus() {
  const st = state.status;
  $('current-model').textContent = st.current;
  $('stack').replaceChildren(...st.accepted_stack.map((m) => el('li', { text: m })));
  $('models').replaceChildren(...st.models.map((m) => el('tr', {},
    el('td', { class: 'mono', text: m.id, title: `sha256 ${m.sha256}` }),
    el('td', { text: m.kind }),
    el('td', {}, el('span', { class: `pill ${m.status}`, text: m.status })),
  )));
  const sel = $('chat-model');
  const keep = sel.value;
  sel.replaceChildren(...st.models.filter((m) => !['rejected', 'rolled_back'].includes(m.status))
    .map((m) => el('option', { value: m.id, text: `${m.id} (${m.status})` })));
  sel.value = st.models.some((m) => m.id === keep) ? keep : st.current;
  if (!st.rounds.length) {
    $('rounds').replaceChildren(el('p', { class: 'muted', text: 'No rounds yet. Run the verifier self-test, then Run round.' }));
    $('detail').replaceChildren(el('p', { class: 'muted', text: 'Select a round to review it.' }));
    return;
  }
  $('rounds').replaceChildren(...st.rounds.slice().reverse().map((r) => el('button', {
    class: `round-chip${state.selectedRound === r.round ? ' active' : ''}`,
    onclick: () => selectRound(r.round),
  },
  el('span', { class: 'r', text: `Round ${r.round}` }),
  el('span', { class: `pill ${r.decision}`, text: r.decision }),
  el('span', { class: 'muted small mono', text: r.candidate_id || 'no candidate' }))));
  const target = state.selectedRound ?? st.rounds[st.rounds.length - 1].round;
  selectRound(target);
}

/* ---------- round detail ---------- */
async function selectRound(n) {
  state.selectedRound = n;
  for (const chip of document.querySelectorAll('.round-chip')) {
    chip.classList.toggle('active', chip.querySelector('.r').textContent === `Round ${n}`);
  }
  const res = await run('manifest', { round: n }, { quiet: true });
  if (!res || res.failed || !res.json) {
    $('detail').replaceChildren(el('p', { class: 'muted', text: `Could not load round ${n}: ${(res && res.stderr) || 'see log'}` }));
    return;
  }
  renderRound(res.json);
}

function checksList(checks) {
  return el('ul', { class: 'checks' }, Object.entries(checks || {}).map(([k, v]) => el('li', {},
    el('span', { class: v ? 'y' : 'n', text: v ? '✓' : '✗' }), el('span', { text: k }))));
}

function renderRound({ manifest: m, manifest_sha256: msha, candidate_status: cstatus, current }) {
  const d = m.decision || {};
  const cand = m.candidate;
  const parts = [];

  parts.push(el('div', { class: 'detail-head' },
    el('h3', { text: `Round ${m.round}` }),
    el('span', { class: `pill ${d.action}`, text: d.action }),
    cand ? el('span', { class: `pill ${cstatus}`, text: `${cand.id}: ${cstatus}` }) : null,
    el('span', { class: 'muted small', text: m.loop })));

  if (cand && cand.real_training === false) {
    parts.push(el('div', { class: 'banner dry', text: `DRY RUN: trainer "${cand.trainer}" performed no training. Results test the control flow, not learning.` }));
  }
  for (const w of m.warnings || []) parts.push(el('div', { class: 'banner warn', text: w }));

  const boxes = [];
  boxes.push(el('div', { class: 'box' }, el('h4', { text: 'Gate' }), checksList(d.checks),
    el('ul', { class: 'reasons' }, (d.reasons || []).map((r) => el('li', { text: r })))));

  const dev = m.evaluation && m.evaluation.dev_paired;
  if (dev) {
    boxes.push(el('div', { class: 'box' }, el('h4', { text: 'Dev, paired per task' }),
      el('div', { class: 'big', text: `${dev.incumbent_pass} → ${dev.candidate_pass} / ${dev.n_tasks}` }),
      el('dl', { class: 'kv' },
        el('dt', { text: 'wins / losses / ties' }), el('dd', { text: `${dev.wins} / ${dev.losses} / ${dev.ties}` }),
        el('dt', { text: 'exact McNemar p' }), el('dd', { text: dev.p_value.toFixed(4) }),
        el('dt', { text: 'incumbent 95% CI' }), el('dd', { text: dev.incumbent_wilson95.map(pct).join(' – ') }),
        el('dt', { text: 'candidate 95% CI' }), el('dd', { text: dev.candidate_wilson95.map(pct).join(' – ') })),
      el('div', { class: 'chips' }, dev.win_tasks.map((t) => el('span', { class: 'chip win', text: `+ ${t}` })),
        dev.loss_tasks.map((t) => el('span', { class: 'chip loss', text: `− ${t}` })))));
  }

  const regs = (m.evaluation && m.evaluation.regression_paired) || {};
  if (Object.keys(regs).length) {
    boxes.push(el('div', { class: 'box' }, el('h4', { text: 'Regression suites' }),
      el('table', {}, el('thead', {}, el('tr', {}, el('th', { text: 'suite' }), el('th', { text: 'incumbent' }),
        el('th', { text: 'candidate' }), el('th', { text: 'losses' }))),
      el('tbody', {}, Object.entries(regs).map(([name, r]) => el('tr', {},
        el('td', { text: name }), el('td', { text: `${r.incumbent_pass}/${r.n_tasks}` }),
        el('td', { text: `${r.candidate_pass}/${r.n_tasks}` }),
        el('td', { class: 'mono', text: r.loss_tasks.join(', ') || '—' })))))));
  }

  const c = m.curriculum;
  if (c && c.n_tasks) {
    const w = (x) => `${(100 * x / c.n_tasks).toFixed(1)}%`;
    const bar = el('div', { class: 'bar' });
    for (const [cls, n] of [['all', c.all_pass], ['mixed', c.mixed], ['none', c.none_pass]]) {
      const s = el('span', { class: cls, title: `${cls}: ${n}` });
      s.style.width = w(n);
      bar.append(s);
    }
    boxes.push(el('div', { class: 'box' }, el('h4', { text: 'Curriculum (train tasks)' }), bar,
      el('dl', { class: 'kv' },
        el('dt', { text: 'all pass' }), el('dd', { text: c.all_pass }),
        el('dt', { text: 'mixed (learnable)' }), el('dd', { text: `${c.mixed} (${pct(c.mixed_fraction)})` }),
        el('dt', { text: 'none pass' }), el('dd', { text: c.none_pass }),
        el('dt', { text: 'verified / candidates' }), el('dd', { text: `${m.verification.n_passed} / ${m.verification.n_candidates}` }))));
  }

  const ds = m.dataset;
  boxes.push(el('div', { class: 'box' }, el('h4', { text: 'Data and lineage' }),
    el('dl', { class: 'kv' },
      el('dt', { text: 'new verified examples' }), el('dd', { text: ds.new.n }),
      el('dt', { text: 'train set' }), el('dd', { text: `${ds.train.n} (${ds.train.n_verified} verified + ${ds.train.n_replay} replay)` }),
      el('dt', { text: 'strategy' }), el('dd', { text: ds.train.strategy }),
      el('dt', { text: 'incumbent' }), el('dd', { text: m.incumbent.id }),
      cand ? [el('dt', { text: 'candidate parent' }), el('dd', { text: cand.parent }),
        el('dt', { text: 'learning rate' }), el('dd', { text: cand.lr })] : null,
      el('dt', { text: 'seeds' }), el('dd', { text: Object.entries(m.seeds).map(([k, v]) => `${k}=${v}`).join(' ') }))));

  boxes.push(el('div', { class: 'box' }, el('h4', { text: 'Hashes (reproducibility)' }),
    el('dl', { class: 'kv' }, [
      ['manifest', msha], ['code', m.code_sha256], ['config', m.config_sha256], ['base', m.base.sha256],
      ['verifier', m.verifier.hash], ['train data', ds.train.sha256], ['candidate', cand && cand.sha256],
    ].filter(([, v]) => v).map(([k, v]) => [el('dt', { text: k }), el('dd', { text: short(v), title: v })]))));

  parts.push(el('div', { class: 'grid2' }, boxes));

  if (cand && cstatus === 'held') {
    const reason = el('input', { type: 'text', maxlength: 500, placeholder: 'what did you review? (required)' });
    const stale = current !== m.incumbent.id;
    parts.push(el('div', { class: 'box promote-box' },
      el('h4', { text: 'Manual review' }),
      el('p', { class: 'small muted', text: stale
        ? `The current model is now ${current}, not ${m.incumbent.id}; this candidate was evaluated against an older incumbent. Run a new round instead.`
        : 'All gates passed and automatic promotion is off. Promote only after reviewing the paired results above.' }),
      el('div', { class: 'promote-row' }, reason,
        el('button', {
          class: 'primary promote-btn', disabled: stale || state.busy,
          onclick: async () => {
            const res = await run('promote', { modelId: cand.id, reason: reason.value });
            if (res && !res.failed) { toast(`Promoted ${cand.id}`); refresh(); }
          },
        }, 'Promote'))));
  }

  $('detail').replaceChildren(...parts);
}

/* ---------- setup: doctor + model ---------- */
async function runDoctor() {
  const res = await run('doctor', {}, { quiet: true });
  const j = res && res.json;
  if (!j) { toast('Check failed to run: is Python with bst installed? See the log.', true); return; }
  $('doctor').replaceChildren(
    el('li', {}, el('span', { class: j.ready_for_real_runs ? 'y' : 'o', text: j.ready_for_real_runs ? '✓' : '!' }),
      el('span', { class: j.ready_for_real_runs ? 'ready' : 'notready',
        text: j.ready_for_real_runs ? 'Ready for real runs' : 'Not ready yet: fix the red items, then run the check again' })),
    ...j.checks.map((c) => el('li', {},
      el('span', { class: c.ok ? 'y' : (c.required ? 'n' : 'o'), text: c.ok ? '✓' : (c.required ? '✗' : '•') }),
      el('span', {}, el('b', { text: c.name }), ' ', el('span', { class: 'det', text: c.detail })),
      c.fix ? el('span', { class: 'fix', text: `→ ${c.fix}` }) : null)));
}

async function loadPresets() {
  const res = await run('presets', {}, { quiet: true });
  const p = (res && res.json) || {};
  $('presets').replaceChildren(...Object.entries(p).map(([key, v]) => el('button', {
    class: `preset${state.preset === key ? ' active' : ''}`,
    onclick: () => { state.preset = key; loadPresets(); },
  }, el('b', { text: v.name.split('/')[1] }), el('span', { text: v.size }), el('span', { text: v.note }),
  el('span', { text: `Licence: ${v.licence}` }))));
}

function showQuickstart(j) {
  const box = $('quickstart-result');
  box.hidden = false;
  box.replaceChildren(el('h4', { text: 'Model ready' }), el('dl', { class: 'kv' },
    el('dt', { text: 'model' }), el('dd', { text: j.model }),
    j.revision ? [el('dt', { text: 'pinned revision' }), el('dd', { text: j.revision })] : null,
    el('dt', { text: 'weights' }), el('dd', { text: j.downloaded_to || '—' }),
    el('dt', { text: 'config (selected)' }), el('dd', { text: j.config_path }),
    el('dt', { text: 'licence' }), el('dd', { text: j.licence })),
  ...(j.warnings || []).map((w) => el('div', { class: 'banner warn', text: w })),
  el('p', { class: 'small muted', text: 'Next: Step 3 below (Init, Self-test, Run round).' }));
}

async function quickstartWith(args) {
  toast('Setting up the model… a first download can take several minutes.');
  const res = await run('quickstart', args);
  if (res && res.json && !res.failed) { showQuickstart(res.json); toast('Model ready and config selected'); state.selectedRound = null; refresh(); }
}

/* ---------- try it ---------- */
async function ask() {
  const modelId = $('chat-model').value;
  const prompt = $('chat-prompt').value;
  if (!modelId) { toast('Init the workspace first (Setup tab).', true); return; }
  $('chat-out').replaceChildren(el('p', { class: 'muted', text: `Loading ${modelId} and thinking…` }));
  const res = await run('chat', { modelId, prompt, compareBase: $('chat-compare').checked });
  if (!res || res.failed || !res.json) { $('chat-out').replaceChildren(); return; }
  const r = res.json.results[0];
  $('chat-out').replaceChildren(
    el('div', { class: 'box' }, el('h4', { text: res.json.model }), el('pre', { text: r.answer })),
    r.base_answer !== undefined && r.base_answer !== null
      ? el('div', { class: 'box' }, el('h4', { text: 'base (adapter off)' }), el('pre', { text: r.base_answer })) : null);
}

/* ---------- wiring ---------- */
function wire() {
  bst.onLog(({ stream, line }) => log(stream, line));
  for (const b of document.querySelectorAll('[data-tab]')) b.addEventListener('click', () => showTab(b.dataset.tab));
  $('btn-doctor').addEventListener('click', runDoctor);
  $('btn-quickstart').addEventListener('click', () => quickstartWith({ preset: state.preset }));
  $('btn-local-model').addEventListener('click', async () => {
    const folder = await bst.pickModelFolder();
    if (folder) quickstartWith({ localPath: folder });
  });
  $('btn-chat').addEventListener('click', ask);
  $('btn-export').addEventListener('click', async () => {
    if (!state.status) return;
    const res = await run('export', { modelId: state.status.current, ollamaName: $('ollama-name').value.trim() });
    if (res && res.json && !res.failed) toast(`Ollama model "${res.json.ollama.name}" created. Select it in WorkBot as the local muscle model.`);
  });

  for (const b of document.querySelectorAll('[data-pick]')) {
    b.addEventListener('click', async () => {
      const v = await bst.pick(b.dataset.pick);
      if (v) { state.selectedRound = null; refresh(); }
    });
  }
  $('btn-auto-python').addEventListener('click', async () => { await bst.resetPython(); refresh(); });
  $('btn-open-ws').addEventListener('click', () => bst.openWorkspace());
  $('btn-refresh').addEventListener('click', refresh);
  $('btn-clear-log').addEventListener('click', () => $('log').replaceChildren());

  for (const b of document.querySelectorAll('[data-cmd]')) {
    b.addEventListener('click', async () => {
      const cmd = b.dataset.cmd;
      const res = await run(cmd, cmd === 'round' ? { sweep: b.dataset.sweep === '1' } : {});
      if (!res || res.failed) { if (cmd === 'consistency' || cmd === 'check-splits') refresh(); return; }
      const j = res.json || {};
      if (cmd === 'selftest') toast(`Self-test ${j.passed ? 'PASSED' : 'FAILED'} · secure sandbox: ${j.secure_sandbox}`, !j.passed);
      else if (cmd === 'round') { state.selectedRound = j.round; showTab('review'); toast(`Round ${j.round}: ${j.decision && j.decision.action}`); }
      else if (cmd === 'consistency') toast(j.consistent ? 'Registry consistent' : `Problems:\n${(j.problems || []).join('\n')}`, !j.consistent);
      else if (cmd === 'check-splits') toast(j.clean ? 'Splits clean: no leakage' : `Leakage:\n${(j.issues || []).slice(0, 5).join('\n')}`, !j.clean);
      else if (cmd === 'init') toast('Workspace initialised');
      refresh();
    });
  }

  $('btn-reproduce').addEventListener('click', async () => {
    if (!state.status) return;
    const res = await run('reproduce', { modelId: state.status.current });
    if (res && res.json) toast(res.json.reproduced ? `${res.json.model_id} reproduced exactly` : 'Reproduction FAILED (see log)', !res.json.reproduced);
  });
  $('btn-sealed').addEventListener('click', async () => {
    if (!state.status) return;
    const res = await run('confirm-sealed', { modelId: state.status.current });
    if (res && res.json && !res.failed) toast(`Sealed: ${res.json.n_pass}/${res.json.n_tasks} · use ${res.json.uses}/${res.json.limit}`);
  });
  $('btn-rollback').addEventListener('click', async () => {
    const reason = $('rollback-reason').value;
    const res = await run('rollback', { reason });
    if (res && res.json && !res.failed) {
      toast(`Rolled back ${res.json.rolled_back}; current is ${res.json.current}`);
      $('rollback-reason').value = '';
      refresh();
    }
  });
}

wire();
loadPresets();
refresh();
