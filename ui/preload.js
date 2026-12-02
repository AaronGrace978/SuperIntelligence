'use strict';
const { contextBridge, ipcRenderer } = require('electron');

// The page gets exactly these functions and nothing else from Node/Electron.
contextBridge.exposeInMainWorld('bst', {
  settings: () => ipcRenderer.invoke('settings:get'),
  pick: (which) => ipcRenderer.invoke('settings:pick', which),
  resetPython: () => ipcRenderer.invoke('settings:reset-python'),
  pickModelFolder: () => ipcRenderer.invoke('dialog:model-folder'),
  openWorkspace: () => ipcRenderer.invoke('workspace:open'),
  run: (command, args) => ipcRenderer.invoke('bst:run', command, args),
  onLog: (fn) => {
    const handler = (_e, msg) => fn(msg);
    ipcRenderer.on('bst:log', handler);
    return () => ipcRenderer.removeListener('bst:log', handler);
  },
});
