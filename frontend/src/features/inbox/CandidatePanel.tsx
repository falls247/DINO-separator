import { Link } from 'react-router-dom';
import type { InboxItem } from '../../api/types';
import { Badge, Button } from '../../components/ui';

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
        <div className="rounded-md border border-warn bg-warn-soft px-2.5 py-1.5 text-xs text-warn">どの分類対象にも当てはまらない可能性がある。該当なしフォルダへ移す、または候補から選ぶ。</div>
      )}
      {isMixed && (
        <div className="rounded-md border border-mixed bg-mixed-soft px-2.5 py-1.5 text-xs text-mixed">複数の分類対象が混ざっている疑い。分類対象が異なる候補から1つ選ぶ。</div>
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
                </span>
                <span className="font-bold tnum">{(c.score * 100).toFixed(1)}%</span>
              </button>
            </li>
          ))}
        </ol>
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
