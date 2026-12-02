'use strict';
const { app, BrowserWindow, ipcMain, dialog, shell } = require('electron');
const fs = require('node:fs');
const path = require('node:path');
const { getSpec, buildArgv, runBst, defaultPython } = require('./bst-runner');

let win = null;
let busy = null; // name of the mutating command currently running

function settingsFile() {
  return path.join(app.getPath('userData'), 'settings.json');
}

function loadSettings() {
  const s = { repoDir: '', python: '', configPath: '' };
  try {
    Object.assign(s, JSON.parse(fs.readFileSync(settingsFile(), 'utf8')));
  } catch { /* first run */ }
  // Test/automation overrides.
  if (process.env.BST_CONSOLE_REPO) s.repoDir = process.env.BST_CONSOLE_REPO;
  if (process.env.BST_CONSOLE_CONFIG) s.configPath = process.env.BST_CONSOLE_CONFIG;
  if (process.env.BST_CONSOLE_PYTHON) s.python = process.env.BST_CONSOLE_PYTHON;
  return s;
}

function saveSettings(s) {
  fs.mkdirSync(path.dirname(settingsFile()), { recursive: true });
  fs.writeFileSync(settingsFile(), JSON.stringify(s, null, 2));
}

let settings;

function createWindow() {
  win = new BrowserWindow({
    width: 1360,
    height: 900,
    minWidth: 980,
    minHeight: 640,
    backgroundColor: '#0d0f12',
    title: 'SuperIntelligence Console',
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      webSecurity: true,
      spellcheck: false,
    },
  });
  // No navigation away from the bundled page and no new windows.
  win.webContents.on('will-navigate', (e) => e.preventDefault());
  win.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
  win.loadFile(path.join(__dirname, 'renderer', 'index.html'));
}

ipcMain.handle('settings:get', () => ({
  ...settings,
  effectivePython: settings.python || defaultPython(settings.repoDir),
  platform: process.platform,
  versions: { electron: process.versions.electron, node: process.versions.node, app: app.getVersion() },
}));

ipcMain.handle('settings:pick', async (_e, which) => {
  const opts = {
    repoDir: { title: 'Choose your SuperIntelligence folder', properties: ['openDirectory'] },
    configPath: {
      title: 'Choose a bst config',
      properties: ['openFile'],
      defaultPath: settings.repoDir ? path.join(settings.repoDir, 'configs') : undefined,
      filters: [{ name: 'TOML config', extensions: ['toml'] }],
    },
    python: { title: 'Choose the Python interpreter that has bst installed', properties: ['openFile'] },
  }[which];
  if (!opts) throw new Error('unknown setting');
  const res = await dialog.showOpenDialog(win, opts);
  if (res.canceled || !res.filePaths[0]) return null;
  settings[which] = res.filePaths[0];
  saveSettings(settings);
  return settings[which];
});

ipcMain.handle('dialog:model-folder', async () => {
  const res = await dialog.showOpenDialog(win, {
    title: 'Choose the downloaded model folder (the one with .safetensors files, not GGUF)',
    properties: ['openDirectory'],
  });
  return res.canceled ? null : res.filePaths[0] || null;
});

ipcMain.handle('settings:reset-python', () => {
  settings.python = '';
  saveSettings(settings);
  return defaultPython(settings.repoDir);
});

ipcMain.handle('workspace:open', async () => {
  if (!settings.repoDir) return false;
  const runs = path.join(settings.repoDir, 'runs');
  await shell.openPath(fs.existsSync(runs) ? runs : settings.repoDir);
  return true;
});

ipcMain.handle('bst:run', async (_e, command, args) => {
  const spec = getSpec(command);
  if (spec.mutates && busy) throw new Error(`"${busy}" is still running`);
  buildArgv(command, args, settings); // validate before asking for confirmation
  if (spec.confirm && !process.env.BST_CONSOLE_AUTOCONFIRM) {
    // Confirmation is shown by the main process, so the page cannot skip it.
    const res = await dialog.showMessageBox(win, {
      type: 'warning',
      buttons: ['Cancel', 'Confirm'],
      defaultId: 0,
      cancelId: 0,
      title: 'Confirm',
      message: spec.confirm(args || {}),
    });
    if (res.response !== 1) return { cancelled: true };
  }
  if (spec.mutates) busy = command;
  const id = `${Date.now()}-${command}`;
  const send = (stream, line) => {
    // Read-only lookups (status, manifest...) only log their command line and errors.
    if (!spec.mutates && stream === 'stdout') return;
    if (win && !win.isDestroyed()) win.webContents.send('bst:log', { id, command, stream, line });
  };
  try {
    send('meta', `$ bst ${command}`);
    const res = await runBst(command, args, settings, send);
    send('meta', `exit ${res.code}`);
    // quickstart writes a config inside <repo>/configs; switch to it automatically.
    if (command === 'quickstart' && res.code === 0 && res.json && typeof res.json.config_path === 'string') {
      const cfg = path.resolve(res.json.config_path);
      const configsDir = path.resolve(settings.repoDir, 'configs') + path.sep;
      if (cfg.startsWith(configsDir) && cfg.endsWith('.toml')) {
        settings.configPath = cfg;
        saveSettings(settings);
      }
    }
    return { id, code: res.code, json: res.json, stderr: res.stderr.slice(-4000) };
  } finally {
    if (spec.mutates) busy = null;
  }
});

app.whenReady().then(() => {
  settings = loadSettings();
  createWindow();
  app.on('activate', () => { if (BrowserWindow.getAllWindows().length === 0) createWindow(); });
});

app.on('window-all-closed', () => { if (process.platform !== 'darwin') app.quit(); });
