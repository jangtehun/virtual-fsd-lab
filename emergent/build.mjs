// Inlines src/engine.js, src/ui.js and src/style.css into a single self-contained index.html.
import fs from 'node:fs';
const r = (p) => fs.readFileSync(new URL(p, import.meta.url), 'utf8');
let html = r('./src/template.html');
html = html.replace('/*__CSS__*/', () => r('./src/style.css'))
  .replace('/*__ENGINE__*/', () => r('./src/engine.js'))
  .replace('/*__UI__*/', () => r('./src/ui.js'));
fs.writeFileSync(new URL('./index.html', import.meta.url), html);
console.log('index.html', (Buffer.byteLength(html) / 1024).toFixed(1), 'KB');
