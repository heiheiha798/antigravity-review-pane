import { build, transform } from 'esbuild';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const srcDir = path.join(__dirname, 'src');
const outHtmlPath = path.join(rootDir, 'dist', 'sidecar.html');

async function main() {
  const result = await build({
    entryPoints: [path.join(srcDir, 'app.ts')],
    bundle: true,
    write: false,
    format: 'iife',
    target: ['es2020'],
    charset: 'utf8',
    minify: true,
    treeShaking: true,
    sourcemap: false,
  });

  const jsCode = result.outputFiles[0].text;
  const rawCss = fs.readFileSync(path.join(srcDir, 'styles.css'), 'utf8');
  const cssRes = await transform(rawCss, { loader: 'css', minify: true });
  const template = fs.readFileSync(path.join(srcDir, 'template.html'), 'utf8');

  const safeJs = jsCode.replace(/<\/script>/gi, '<\\/script>');
  const safeCss = cssRes.code.replace(/<\/style>/gi, '<\\/style>');

  const html = template
    .replace('/*__INLINE_CSS__*/', () => safeCss)
    .replace('/*__INLINE_JS__*/', () => safeJs);

  fs.mkdirSync(path.dirname(outHtmlPath), { recursive: true });
  fs.writeFileSync(outHtmlPath, html, 'utf8');
  const sizeKb = (Buffer.byteLength(html, 'utf8') / 1024).toFixed(1);
  console.log(`Built ${outHtmlPath} (${sizeKb} KB)`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
