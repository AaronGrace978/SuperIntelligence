# SuperIntelligence Console (Electron)

A desktop review console for `bst`. Every action calls the same `python -m bst` commands as the CLI, through a fixed whitelist in the main process.

![console](../docs/console.png)

## Run from source

```bash
cd ui
npm ci
npm start
```

Then choose your SuperIntelligence folder, a config (`configs/dryrun.toml`, or `configs/dryrun_docker.toml` on Windows) and, if needed, a Python interpreter. A `.venv` in the repo folder is used automatically. Click **Init workspace**, then **Verifier self-test**, then **Run round**.

## Security model

- `contextIsolation`, `sandbox`, no `nodeIntegration`, a strict CSP, no remote content, navigation and new windows blocked.
- The page can only call a small preload API. The main process validates every command against a whitelist (`bst-runner.js`) and spawns Python without a shell. Model IDs must match `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`, and reasons must be one line of 3–500 characters. No path can pass `--force`.
- Promote, rollback and sealed-test confirmations are shown by the main process, so the page cannot skip them. One mutating command runs at a time.
- Registry and manifest data is rendered with `textContent` only.

## Tests

```bash
npm test
```

```bash
xvfb-run -a node test/e2e.mjs
```

`npm test` covers the whitelist, validation and a real CLI call. `test/e2e.mjs` launches the real app against a throwaway dry-run workspace and clicks through init → self-test → round → promote → rollback → consistency → reproduce. Its Linux version needs Playwright and Xvfb.

## Release (Windows)

Bump `version` in `package.json` and add `docs/releases/ui-v<version>.md`. Then either push a tag `ui-v<version>`, or open **Actions → Release Windows console → Run workflow** with **publish** ticked. `.github/workflows/release-console.yml` builds the NSIS installer and the portable exe on `windows-latest` and publishes the GitHub release with SHA-256 checksums.
