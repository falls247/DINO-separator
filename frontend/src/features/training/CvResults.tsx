import { useState } from 'react';
import { libraryThumbUrl } from '../../api/client';
import { useCvResults } from '../../api/queries';
import type { CvResultItem } from '../../api/types';
import { Button, ErrorNote, pct } from '../../components/ui';

/** 混同行列で選んだセルの画像一覧。対角は確率の低い順、それ以外は高い順（サーバー側の並び）。 */
export function CvResultsPanel({ version, truth, predicted, onClose }: { version: number; truth: string; predicted: string; onClose: () => void }) {
  const q = useCvResults(version, truth, predicted);
  const first = q.data?.pages[0];
  const items = q.data?.pages.flatMap((p) => p.items) ?? [];
  const diag = truth === predicted;
  return (
    <section className="mt-3 rounded-md border border-border bg-surface2 p-3" aria-label="選択したセルの画像">
      <header className="mb-2 flex items-center justify-between gap-2">
        <h4 className="font-bold">
          正解 {truth} → 予測 {predicted}
          {first?.available && <span className="ml-2 text-xs font-normal text-muted tnum">{first.total.toLocaleString()} 件・{diag ? '正解したが確率が低い順' : '確率が高い順'}</span>}
        </h4>
        <Button onClick={onClose} className="!px-2 !py-0.5 text-xs">閉じる</Button>
      </header>
      {q.error ? (
        <ErrorNote error={q.error} onRetry={() => void q.refetch()} />
      ) : q.isPending ? (
        <p className="text-muted">読み込み中…</p>
      ) : first && !first.available ? (
        <p className="text-muted">この版には画像ごとの結果がない（再学習すると保存される）。</p>
      ) : items.length === 0 ? (
        <p className="text-muted">該当する画像がない。</p>
      ) : (
        <>
          <ul className="grid grid-cols-1 gap-2 md:grid-cols-2 xl:grid-cols-3">
            {items.map((it) => (
              <CvItem key={`${it.sha256}:${it.path}`} it={it} />
            ))}
          </ul>
          {q.hasNextPage && (
            <Button className="mt-2" disabled={q.isFetchingNextPage} onClick={() => void q.fetchNextPage()}>
              {q.isFetchingNextPage ? '読み込み中…' : `さらに表示（残り ${(first?.total ?? 0) - items.length} 件）`}
            </Button>
          )}
        </>
      )}
    </section>
  );
}

function CvItem({ it }: { it: CvResultItem }) {
  const [missing, setMissing] = useState(false);
  return (
    <li className="flex gap-2 rounded-md border border-border bg-surface p-2">
      <div className="flex h-24 w-24 shrink-0 items-center justify-center overflow-hidden rounded bg-surface2 text-center text-[11px] text-muted">
        {missing ? (
          '見つからない'
        ) : (
          <img src={libraryThumbUrl(it.sha256)} alt={it.path} loading="lazy" onError={() => setMissing(true)} className="h-full w-full object-contain" />
        )}
      </div>
      <div className="min-w-0 flex-1 text-xs">
        <div className="truncate font-medium" title={it.path}>
          {it.path}
        </div>
        <div className="text-muted tnum">最大確率 {pct(it.max_prob, 1)}・類似度 {it.max_sim.toFixed(2)}</div>
        <ol className="mt-1 space-y-0.5 tnum">
          {it.candidates.map((c, i) => (
            <li key={c.path} className="flex justify-between gap-2">
              <span className="truncate" title={c.path}>
                {i + 1}. {c.path}
              </span>
              <span className="text-muted">{pct(c.score, 1)}</span>
            </li>
          ))}
        </ol>
      </div>
    </li>
  );
}
