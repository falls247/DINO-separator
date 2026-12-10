import { hashString } from './rng';

const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c] ?? c);

/**
 * サンプル画像（外部取得なし）。縦長・横長・正方形が切り取られていないことを目視できるよう、
 * 太い枠、四隅の印、寸法ラベルを描く。
 */
export function sampleSvg(id: string, width: number, height: number, label: string, longSide?: number): string {
  // サムネイルは表示サイズ（長辺）を小さくして、描画コストを実画像のサムネイル並みにする
  const k = longSide ? Math.min(1, longSide / Math.max(width, height)) : 1;
  const outW = Math.round(width * k);
  const outH = Math.round(height * k);
  const h = hashString(id) % 360;
  const m = Math.min(width, height);
  const fs = Math.round(m / 11);
  const bw = Math.round(m / 40);
  const corner = Math.round(m / 8);
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${outW}" height="${outH}">
<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="hsl(${h} 55% 62%)"/><stop offset="1" stop-color="hsl(${(h + 70) % 360} 50% 38%)"/></linearGradient></defs>
<rect width="${width}" height="${height}" fill="url(#g)"/>
<circle cx="${width * 0.65}" cy="${height * 0.38}" r="${m * 0.22}" fill="hsl(${(h + 160) % 360} 60% 78%)" opacity="0.85"/>
<polygon points="${width * 0.12},${height * 0.88} ${width * 0.45},${height * 0.52} ${width * 0.78},${height * 0.88}" fill="hsl(${(h + 30) % 360} 45% 22%)" opacity="0.8"/>
<rect x="${bw / 2}" y="${bw / 2}" width="${width - bw}" height="${height - bw}" fill="none" stroke="#fff" stroke-width="${bw}"/>
<path d="M0 0H${corner}V${bw}H${bw}V${corner}H0Z" fill="#e11d48"/>
<path d="M${width} ${height}H${width - corner}V${height - bw}H${width - bw}V${height - corner}H${width}Z" fill="#2563eb"/>
<text x="${width / 2}" y="${height * 0.12}" font-family="sans-serif" font-size="${fs}" font-weight="700" fill="#fff" text-anchor="middle">${esc(label)}</text>
<text x="${width / 2}" y="${height * 0.96}" font-family="sans-serif" font-size="${Math.round(fs * 0.8)}" fill="#fff" text-anchor="middle">${width}×${height}</text>
</svg>`;
}
