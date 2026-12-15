// 実バックエンド E2E 用のテストデータを作る。使い方: node scripts/make-test-data.mjs <出力フォルダ>
import { deflateSync } from 'node:zlib';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const crcTable = Array.from({ length: 256 }, (_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c >>> 0;
});
const crc = (buf) => {
  let c = 0xffffffff;
  for (const b of buf) c = crcTable[(c ^ b) & 255] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
};
const chunk = (type, data) => {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length);
  const td = Buffer.concat([Buffer.from(type), data]);
  const c = Buffer.alloc(4);
  c.writeUInt32BE(crc(td));
  return Buffer.concat([len, td, c]);
};
function png(w, h, rgb, seed) {
  const raw = Buffer.alloc((w * 3 + 1) * h);
  let s = seed;
  const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  for (let y = 0; y < h; y++) {
    raw[y * (w * 3 + 1)] = 0;
    for (let x = 0; x < w; x++) {
      const o = y * (w * 3 + 1) + 1 + x * 3;
      const shade = 0.85 + 0.3 * (x / w) * (y / h);
      for (let k = 0; k < 3; k++) raw[o + k] = Math.max(0, Math.min(255, Math.round(rgb[k] * shade + (rnd() - 0.5) * 24)));
    }
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0);
  ihdr.writeUInt32BE(h, 4);
  ihdr[8] = 8;
  ihdr[9] = 2;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
}

const out = process.argv[2];
if (!out) throw new Error('出力フォルダを指定する');
const shapes = [[96, 144], [144, 96], [112, 112]];
const classes = {
  '動物': [220, 60, 50],
  '風景': [50, 190, 70],
  '乗り物/旅客': [50, 80, 220],
  '乗り物/貨物': [230, 200, 40],
};
let seed = 1;
for (const [path, rgb] of Object.entries(classes)) {
  const dir = join(out, 'library', path);
  mkdirSync(dir, { recursive: true });
  for (let i = 0; i < 10; i++) {
    const [w, h] = shapes[i % 3];
    writeFileSync(join(dir, `img_${String(i).padStart(2, '0')}.png`), png(w, h, rgb, seed++));
  }
}
mkdirSync(join(out, 'temp'), { recursive: true });
mkdirSync(join(out, 'unknown'), { recursive: true });
mkdirSync(join(out, 'upload'), { recursive: true });
// アップロード用（temp には置かない）：動物に近い赤、風景に近い緑、どれにも似ない紫
const ups = [['up_red', [215, 65, 55]], ['up_green', [55, 185, 75]], ['up_purple', [150, 40, 200]]];
ups.forEach(([n, rgb], i) => writeFileSync(join(out, 'upload', `${n}.png`), png(...shapes[i], rgb, 900 + i)));
// temp に最初からある画像
writeFileSync(join(out, 'temp', 'pre_red.png'), png(100, 140, [225, 55, 45], 777));
console.log('ok', out);
