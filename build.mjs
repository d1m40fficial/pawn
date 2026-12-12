import { build } from 'esbuild';
import { mkdir, readFile, writeFile, copyFile, stat } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { join } from 'node:path';

const root = process.cwd();
const site = join(root, 'docs');
const assets = join(site, 'assets');

async function main() {
  await mkdir(assets, { recursive: true });

  await build({
    entryPoints: [join(root, 'src/app.js')],
    bundle: true,
    minify: true,
    format: 'iife',
    target: ['es2020'],
    outfile: join(assets, 'app.js'),
    legalComments: 'none',
  });

  await build({
    entryPoints: [join(root, 'src/worker.js')],
    bundle: true,
    minify: true,
    format: 'iife',
    target: ['es2020'],
    outfile: join(assets, 'worker.js'),
    legalComments: 'none',
  });

  await build({
    entryPoints: [join(root, 'src/style.css')],
    bundle: true,
    minify: true,
    outfile: join(assets, 'style.css'),
    legalComments: 'none',
  });

  await copyFile(join(root, 'src/index.html'), join(site, 'index.html'));
  await copyFile(join(root, 'LICENSE'), join(site, 'LICENSE'));
  await copyFile(join(root, 'THIRD_PARTY_NOTICES.txt'), join(site, 'THIRD_PARTY_NOTICES.txt'));
  await writeFile(join(site, '.nojekyll'), '');

  const rawWeights = join(root, 'weights/pawn-1m.safetensors');
  const gzWeights = join(assets, 'pawn-1m.safetensors.gz');
  if (existsSync(rawWeights)) {
    const raw = await readFile(rawWeights);
    const gz = gzipSync(raw, { level: 9 });
    await writeFile(gzWeights, gz);
    console.log(`weights: ${(raw.length / 1024 / 1024).toFixed(2)} MB -> ${(gz.length / 1024 / 1024).toFixed(2)} MB gzip`);
  } else if (!existsSync(gzWeights)) {
    throw new Error('Не найден weights/pawn-1m.safetensors и нет docs/assets/pawn-1m.safetensors.gz');
  } else {
    console.log('weights: используется уже собранный gzip');
  }

  const files = [
    'index.html',
    'assets/app.js',
    'assets/worker.js',
    'assets/style.css',
    'assets/pawn-1m.safetensors.gz',
  ];
  let total = 0;
  for (const file of files) {
    const info = await stat(join(site, file));
    total += info.size;
    console.log(`${file.padEnd(38)} ${(info.size / 1024).toFixed(1)} KB`);
  }
  console.log(`docs total: ${(total / 1024 / 1024).toFixed(2)} MB`);
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
