import fs from 'node:fs'; import vm from 'node:vm'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
const HERE = path.dirname(fileURLToPath(import.meta.url));
export function loadEngine() {
  const html = fs.readFileSync(path.join(HERE, '..', 'index.html'), 'utf8');
  const m = html.match(/<script id="engine">([\s\S]*?)<\/script>/);
  if (!m) throw new Error('engine script not found in index.html');
  const ctx = { btoa, atob, console }; vm.createContext(ctx); vm.runInContext(m[1], ctx);
  return ctx.Emergent;
}
