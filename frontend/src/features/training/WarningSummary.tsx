/** 学習の警告（要約・評価結果）を種類ごとにまとめ、フォルダ単位の内訳を折りたたんで出す。 */

export type Warning = { code: string; path: string; message: string };

const LABEL: Record<string, string> = {
  DUPLICATES: '重複画像があるフォルダ',
  SINGLE_IMAGE_EXCLUDED: '画像が1枚のみで学習から外したフォルダ',
  FEW_IMAGES: '画像が少ないフォルダ（第2段は近傍法で判定）',
};
const ORDER = ['SINGLE_IMAGE_EXCLUDED', 'FEW_IMAGES', 'DUPLICATES'];

export type WarningGroup = { code: string; label: string; paths: { path: string; items: { text: string; n: number }[] }[] };

/** 学習器の英語メッセージを日本語にし、先頭のフォルダ名は除く（フォルダ名は別に表示するため）。 */
export function describe(w: Warning): string {
  let m = w.message;
  if (m.startsWith(`${w.path}: `)) m = m.slice(w.path.length + 2);
  if (m === 'identical image already used') return '同じフォルダ内で重複';
  const also = /^identical image also in (.+); ignored here$/.exec(m);
  if (also) return `「${also[1]}」と重複（こちらは除外）`;
  if (m === 'only 1 image; excluded from training') return '画像が1枚のみ';
  // 後半は学習方法で変わる（2段階判定：stage2 uses kNN、一括判定：accuracy may be low）
  const few = /^(\d+) images \(< (\d+)\); (?:stage2 uses kNN|accuracy may be low)$/.exec(m);
  if (few) return `${few[1]} 枚（${few[2]} 枚未満）`;
  return m;
}

export function groupWarnings(ws: readonly Warning[]): WarningGroup[] {
  const byCode = new Map<string, Map<string, Map<string, number>>>();
  for (const w of ws) {
    const paths = byCode.get(w.code) ?? new Map<string, Map<string, number>>();
    byCode.set(w.code, paths);
    const items = paths.get(w.path) ?? new Map<string, number>();
    paths.set(w.path, items);
    const text = describe(w);
    items.set(text, (items.get(text) ?? 0) + 1);
  }
  const rank = (c: string) => (ORDER.includes(c) ? ORDER.indexOf(c) : ORDER.length);
  return [...byCode.entries()]
    .sort(([a], [b]) => rank(a) - rank(b))
    .map(([code, paths]) => ({
      code,
      label: LABEL[code] ?? code,
      paths: [...paths.entries()].map(([path, items]) => ({ path, items: [...items.entries()].map(([text, n]) => ({ text, n })) })),
    }));
}

export function WarningSummary({ warnings, className = '' }: { warnings?: readonly Warning[] | null; className?: string }) {
  const groups = groupWarnings(warnings ?? []);
  if (!groups.length) return null;
  return (
    <div className={`space-y-1 text-xs text-warn ${className}`} aria-label="警告">
      {groups.map((g) => (
        <details key={g.code}>
          <summary className="cursor-pointer">
            ⚠ {g.label}：{g.paths.length.toLocaleString()} 件
          </summary>
          <ul className="ml-4 mt-1 max-h-60 space-y-0.5 overflow-auto">
            {g.paths.map((p) => (
              <li key={p.path}>
                <span className="font-bold">{p.path || '（ルート）'}</span>
                {' — '}
                {p.items.map((it) => (it.n > 1 ? `${it.text} ×${it.n}` : it.text)).join('、')}
              </li>
            ))}
          </ul>
        </details>
      ))}
    </div>
  );
}
