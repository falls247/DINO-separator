import type { Job } from '../api/types';

type Progress = Job['progress'];

/** バイト数を GB・MB で表す。 */
export function fmtBytes(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)} GB`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(0)} MB`;
  return `${Math.max(0, Math.round(n / 1e3))} KB`;
}

/** 残り時間の目安。 */
export function fmtDuration(sec: number): string {
  if (sec < 60) return '1 分未満';
  const m = Math.round(sec / 60);
  if (m < 60) return `約 ${m} 分`;
  return `約 ${Math.floor(m / 60)} 時間 ${m % 60} 分`;
}

/** 進捗バーの下に出す内訳（件数・バイト数・速度・残り時間）。内訳がない進捗では空。 */
export function progressFacts(p: Progress): string[] {
  const d = p.detail;
  if (!d) return [];
  const n = (x: number) => x.toLocaleString();
  const out: string[] = [];
  if (d.stage === 'listing') return [`一覧を作成中：画像 ${n(p.done)} 枚`];
  if (d.stage === 'hashing') {
    out.push(`ハッシュ計算 ${n(d.computed ?? 0)} 枚`, `計算済み ${n(d.cached ?? 0)} 枚（対象外）`);
    if (d.bytes_total) out.push(`${fmtBytes(d.bytes_done ?? 0)} / ${fmtBytes(d.bytes_total)}`);
  } else if (d.todo != null || d.computed || d.cached || d.failed) {
    out.push(`新規計算 ${n(d.computed ?? 0)}${d.todo != null ? ` / ${n(d.todo)}` : ''} 枚`, `キャッシュ済み ${n(d.cached ?? 0)} 枚`);
  }
  if (d.failed) out.push(`失敗 ${n(d.failed)} 枚`);
  if (d.rate != null) out.push(d.rate_unit === 'bytes' ? `${(d.rate / 1e6).toFixed(1)} MB/秒` : `${d.rate.toFixed(1)} 枚/秒`);
  if (d.eta_s != null) out.push(`残り ${fmtDuration(d.eta_s)}`);
  return out;
}
