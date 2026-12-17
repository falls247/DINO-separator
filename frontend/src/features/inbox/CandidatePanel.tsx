import { Link } from 'react-router-dom';
import type { InboxItem } from '../../api/types';
import { libraryThumbUrl } from '../../api/client';
import { Badge, Button } from '../../components/ui';
import { breakdownText, tileSummary, unknownReasons } from './explain';

export interface PanelActions {
  save: (index: number) => void;
  saveUnknown: () => void;
  hold: () => void;
  openPicker: () => void;
}

/** 上位候補（クリック・数字キーで保存）と、候補にない保存先・該当なし・保留の操作。 */
export function CandidatePanel({ item, count, unknownConfigured, actions }: { item: InboxItem; count: number; unknownConfigured: boolean; actions: PanelActions }) {
  const cands = item.candidates ?? [];
  const flags = item.flags ?? [];
  const isUnknown = flags.includes('unknown');
  const isMixed = flags.includes('mixed');
  const isHeld = item.status === 'held';
  const detail = item.detail ?? null;
  const reasons = detail && isUnknown ? unknownReasons(detail) : [];
  const tiles = detail && isMixed ? tileSummary(detail) : [];
  const neighbors = detail?.neighbors ?? [];

  const unknownBtn = (
    <div>
      <Button variant={isUnknown ? 'primary' : 'secondary'} className="w-full" disabled={!unknownConfigured} onClick={actions.saveUnknown}>
        該当なしフォルダへ保存 <kbd>U</kbd>
      </Button>
      {!unknownConfigured && (
        <p className="mt-1 text-xs text-muted">
          該当なし保存先が未設定。<Link to="/settings" className="text-accent underline">設定画面</Link>で指定する。
        </p>
      )}
    </div>
  );

  return (
    <div className="space-y-2.5">
      {isUnknown && (
        <div className="rounded-md border border-warn bg-warn-soft px-2.5 py-1.5 text-xs text-warn">どの分類対象にも当てはまらない可能性がある。該当なしフォルダへ移す、または候補から選ぶ。
          {reasons.length > 0 && <ul className="mt-1 list-disc pl-4">{reasons.map((r) => <li key={r}>{r}</li>)}</ul>}
        </div>
      )}
      {isMixed && (
        <div className="rounded-md border border-mixed bg-mixed-soft px-2.5 py-1.5 text-xs text-mixed">複数の分類対象が混ざっている疑い。分類対象が異なる候補から1つ選ぶ。
          {tiles.length > 0 && <p className="mt-1">タイルの第1候補: {tiles.map((t) => `${t.target}（${t.count}）`).join('、')}</p>}
        </div>
      )}
      {isUnknown && unknownBtn}
      {cands.length === 0 ? (
        <p className="text-muted">候補なし（未分類）。分類を実行するか、<kbd>F</kbd> でフォルダを選ぶ。</p>
      ) : (
        <ol className="space-y-1" aria-label="保存先の候補">
          {cands.slice(0, count).map((c, i) => (
            <li key={c.path}>
              <button type="button" onClick={() => actions.save(i)} className={`flex w-full items-center gap-2 rounded-md border px-2 py-1.5 text-left hover:bg-surface2 ${i === 0 ? 'border-accent' : 'border-border'} ${item.stale ? 'opacity-70' : ''}`}>
                <kbd>{i === 0 ? '1' : i + 1}</kbd>
                <span className="min-w-0 flex-1">
                  <span className="block truncate font-medium" title={c.path}>{c.path}</span>
                  {isMixed && <Badge tone="mixed">{c.target}</Badge>}
                  {breakdownText(c) && <span className="block truncate text-[11px] text-muted" title={breakdownText(c) ?? undefined}>{breakdownText(c)}</span>}
                </span>
                <span className="font-bold tnum">{(c.score * 100).toFixed(1)}%</span>
              </button>
            </li>
          ))}
        </ol>
      )}
      {neighbors.length > 0 && (
        <section aria-label="似ている学習画像">
          <h3 className="mb-1 text-xs font-medium text-muted">似ている学習画像</h3>
          <ul className="grid grid-cols-5 gap-1">
            {neighbors.slice(0, 5).map((n) => (
              <li key={n.sha256} className="min-w-0" title={`${n.dest}（類似度 ${n.similarity.toFixed(3)}）`}>
                <img src={libraryThumbUrl(n.sha256)} alt={n.dest} loading="lazy" className="aspect-square w-full rounded border border-border object-cover" />
                <span className="block truncate text-[10px] text-muted">{n.dest}</span>
                <span className="block text-[10px] tnum">{n.similarity.toFixed(3)}</span>
              </li>
            ))}
          </ul>
        </section>
      )}
      <Button className="w-full" onClick={actions.openPicker}>
        その他のフォルダを選ぶ… <kbd>F</kbd>
      </Button>
      {!isUnknown && unknownBtn}
      <Button className="w-full" onClick={actions.hold}>
        {isHeld ? '保留を解除' : '保留にする'} <kbd>H</kbd>
      </Button>
      <p className="text-[11px] text-muted"><kbd>Enter</kbd> で第1候補、<kbd>Space</kbd> で拡大</p>
    </div>
  );
}
