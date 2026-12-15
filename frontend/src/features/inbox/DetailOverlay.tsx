import { imageUrl } from '../../api/client';
import type { InboxItem } from '../../api/types';
import { Button } from '../../components/ui';
import { CandidatePanel, type PanelActions } from './CandidatePanel';
import { FlagBadges } from './ItemCard';

/** 拡大表示。モーダルにはしない（ホットキーを生かし、保存すると次の画像へ進む）。 */
export function DetailOverlay({ item, count, unknownConfigured, actions, onClose, position }: { item: InboxItem; count: number; unknownConfigured: boolean; actions: PanelActions; onClose: () => void; position: string }) {
  return (
    <div className="fixed inset-0 z-40 flex bg-black/80" role="dialog" aria-label="拡大表示" aria-modal="false">
      <div className="flex min-w-0 flex-1 items-center justify-center p-4" onClick={onClose}>
        <img src={imageUrl.full(item.id)} alt={item.filename} className="max-h-full max-w-full object-contain" />
      </div>
      <aside className="flex w-80 shrink-0 flex-col overflow-auto border-l border-border bg-surface p-4">
        <div className="mb-2 flex items-start justify-between gap-2">
          <div className="min-w-0">
            <div className="truncate font-bold" title={item.filename}>{item.filename}</div>
            <div className="text-xs text-muted tnum">{item.width}×{item.height}・{position}</div>
          </div>
          <Button onClick={onClose} className="!px-2 !py-0.5">閉じる <kbd>Space</kbd></Button>
        </div>
        <div className="mb-3 flex flex-wrap gap-1"><FlagBadges item={item} /></div>
        <CandidatePanel item={item} count={count} unknownConfigured={unknownConfigured} actions={actions} />
        <p className="mt-3 text-[11px] text-muted"><kbd>←</kbd> <kbd>→</kbd> で前後の画像へ移動</p>
      </aside>
    </div>
  );
}
