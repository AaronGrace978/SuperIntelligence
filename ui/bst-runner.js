'use strict';
// Builds and runs `python -m bst ...` commands for the console.
// Only whitelisted commands with validated arguments can run; the renderer
// never supplies a command line. No shell is used (shell: false).
const { spawn } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');

const MODEL_ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/; // never starts with '-' or '.'

function reasonArg(reason) {
  if (typeof reason !== 'string') throw new Error('a reason is required');
  const r = reason.trim();
  if (r.length < 3 || r.length > 500 || /[\r\n\0]/.test(r)) {
    throw new Error('reason must be 3-500 characters on one line');
  }
  return r;
}

function modelArg(id) {
  if (typeof id !== 'string' || !MODEL_ID.test(id)) throw new Error('invalid model id');
  return id;
}

const PRESETS = ['qwen2.5-coder-1.5b', 'qwen2.5-coder-3b', 'qwen2.5-coder-7b'];
const OLLAMA_NAME = /^[a-z0-9][a-z0-9._-]{0,63}(:[a-z0-9._-]{1,32})?$/;

function promptArg(prompt) {
  if (typeof prompt !== 'string' || !prompt.trim() || prompt.length > 4000 || prompt.includes('\0')) {
    throw new Error('prompt must be 1-4000 characters');
  }
  return `--prompt=${prompt}`; // '=' form: a prompt starting with '-' can never be read as a flag
}

function localPathArg(p) {
  if (typeof p !== 'string' || !p.trim() || p.length > 1024 || /[\0\r\n]/.test(p) || !path.isAbsolute(p.trim())) {
    throw new Error('choose an absolute model folder path');
  }
  return `--local-path=${p.trim()}`;
}

// name -> { mutates, confirm?, build(args) -> argv after the subcommand }
const COMMANDS = {
  status: { mutates: false, build: () => [] },
  consistency: { mutates: false, build: () => [] },
  'check-splits': { mutates: false, build: () => [] },
  budget: { mutates: false, noConfig: true, build: () => [] },
  presets: { mutates: false, noConfig: true, build: () => [] },
  doctor: { mutates: false, optionalConfig: true, build: () => [] },
  quickstart: {
    mutates: true,
    noConfig: true,
    build: (a) => {
      if (a && a.localPath) return [localPathArg(a.localPath)];
      if (!a || !PRESETS.includes(a.preset)) throw new Error('choose a model preset');
      return [a.preset];
    },
  },
  chat: {
    mutates: true, // holds the GPU
    build: (a) => [modelArg(a && a.modelId), promptArg(a && a.prompt), ...(a && a.compareBase === true ? ['--compare-base'] : [])],
  },
  export: {
    mutates: true,
    confirm: (a) => `Merge ${a.modelId} and create the Ollama model "${a.ollamaName}"?\n\nThis writes full BF16 weights (several GB) to the runs folder.`,
    build: (a) => {
      if (!a || typeof a.ollamaName !== 'string' || !OLLAMA_NAME.test(a.ollamaName)) {
        throw new Error('Ollama name: lowercase letters, digits, . _ - (optional :tag)');
      }
      return [modelArg(a.modelId), '--ollama', a.ollamaName];
    },
  },
  manifest: {
    mutates: false,
    build: (a) => {
      const n = Number(a && a.round);
      if (!Number.isInteger(n) || n < 1 || n > 1e6) throw new Error('invalid round');
      return [String(n)];
    },
  },
  init: { mutates: true, build: () => [] },
  selftest: { mutates: true, build: () => [] },
  round: { mutates: true, build: (a) => (a && a.sweep === true ? ['--sweep'] : []) },
  reproduce: { mutates: true, build: (a) => [modelArg(a && a.modelId)] },
  promote: {
    mutates: true,
    confirm: (a) => `Promote ${a.modelId} to be the current model?\n\nReason: ${a.reason}`,
    build: (a) => [modelArg(a && a.modelId), '--reason', reasonArg(a && a.reason)],
  },
  rollback: {
    mutates: true,
    confirm: (a) => `Roll back the current model to the previous accepted one?\n\nReason: ${a.reason}`,
    build: (a) => ['--reason', reasonArg(a && a.reason)],
  },
  'confirm-sealed': {
    mutates: true,
    confirm: (a) => `Use one of the limited sealed-test evaluations on ${a.modelId}?\n\nThe sealed set is rate-limited so it never becomes a development signal.`,
    build: (a) => [modelArg(a && a.modelId)],
  },
};

function defaultPython(repoDir, platform = process.platform) {
  const win = platform === 'win32';
  if (repoDir) {
    const venv = win
      ? path.join(repoDir, '.venv', 'Scripts', 'python.exe')
      : path.join(repoDir, '.venv', 'bin', 'python');
    if (fs.existsSync(venv)) return venv;
  }
  return win ? 'python' : 'python3';
}

function getSpec(command) {
  // Own properties only: 'constructor', '__proto__' etc. must not resolve.
  if (typeof command !== 'string' || !Object.hasOwn(COMMANDS, command)) {
    throw new Error(`unknown command: ${command}`);
  }
  return COMMANDS[command];
}

function buildArgv(command, args, settings) {
  const spec = getSpec(command);
  const rest = spec.build(args || {});
  const argv = ['-m', 'bst'];
  if (spec.optionalConfig) {
    if (settings.configPath) argv.push('-c', settings.configPath);
  } else if (!spec.noConfig) {
    if (!settings.configPath) throw new Error('choose a config file first');
    argv.push('-c', settings.configPath);
  }
  argv.push(command, ...rest);
  return argv;
}

function parseJson(stdout) {
  const start = stdout.indexOf('{');
  if (start < 0) return null;
  try {
    return JSON.parse(stdout.slice(start));
  } catch {
    return null;
  }
}

function runBst(command, args, settings, onLine) {
  const argv = buildArgv(command, args, settings);
  if (!settings.repoDir || !fs.existsSync(path.join(settings.repoDir, 'bst', '__init__.py'))) {
    return Promise.reject(new Error('choose your SuperIntelligence folder (it must contain bst/)'));
  }
  const python = settings.python || defaultPython(settings.repoDir);
  return new Promise((resolve, reject) => {
    const child = spawn(python, argv, {
      cwd: settings.repoDir,
      shell: false,
      windowsHide: true,
      env: { ...process.env, PYTHONUNBUFFERED: '1', PYTHONIOENCODING: 'utf-8' },
    });
    let stdout = '';
    let stderr = '';
    const pipe = (stream, name) => {
      let buf = '';
      stream.setEncoding('utf8');
      stream.on('data', (chunk) => {
        if (name === 'stdout') stdout += chunk; else stderr += chunk;
        buf += chunk;
        const lines = buf.split(/\r?\n/);
        buf = lines.pop();
        for (const line of lines) onLine && onLine(name, line);
      });
      stream.on('end', () => { if (buf && onLine) onLine(name, buf); });
    };
    pipe(child.stdout, 'stdout');
    pipe(child.stderr, 'stderr');
    child.on('error', (err) => reject(new Error(`could not start ${python}: ${err.message}`)));
    child.on('close', (code) => resolve({ code, stdout, stderr, json: parseJson(stdout), argv: [python, ...argv] }));
  });
}

module.exports = { PRESETS, COMMANDS, getSpec, buildArgv, runBst, defaultPython, parseJson, reasonArg, modelArg };
