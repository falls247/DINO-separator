import { memo } from 'react';
import { imageUrl } from '../../api/client';
import type { InboxItem } from '../../api/types';
import { Badge } from '../../components/ui';

export const CARD_W = 172;
export const CARD_H = 224;
export const GAP = 10;

export function FlagBadges({ item }: { item: Pick<InboxItem, 'flags' | 'status' | 'hold_reason' | 'stale'> }) {
  const flags = item.flags ?? [];
  return (
    <>
      {flags.includes('unknown') && <Badge tone="warn" title="どの分類対象にも当てはまらない可能性">該当なし</Badge>}
      {flags.includes('mixed') && <Badge tone="mixed" title="複数の分類対象が混ざっている可能性">混在の疑い</Badge>}
      {item.status === 'held' && <Badge tone="neutral" title={item.hold_reason === 'user' ? 'ユーザーが保留にした' : 'フラグにより自動で保留'}>{item.hold_reason === 'user' ? '保留' : '自動保留'}</Badge>}
      {item.stale && <Badge tone="danger" title="分類器の版が変わったため、再分類が必要">古い結果</Badge>}
    </>
  );
}

interface Props {
  item: InboxItem;
  cursor: boolean;
  selected: boolean;
  onClick: (id: string, e: React.MouseEvent) => void;
  onOpen: (id: string) => void;
}

/** 画像は object-contain で全体を表示する（縦長・横長・正方形を切り取らない）。 */
export const ItemCard = memo(function ItemCard({ item, cursor, selected, onClick, onOpen }: Props) {
  const top = item.candidates?.[0];
  const flags = item.flags ?? [];
  const tone = flags.includes('mixed') ? 'border-mixed' : flags.includes('unknown') ? 'border-warn' : 'border-border';
  return (
    <div
      id={`card-${item.id}`}
      role="option"
      aria-selected={selected}
      data-item-id={item.id}
      data-cursor={cursor || undefined}
      onClick={(e) => onClick(item.id, e)}
      onDoubleClick={() => onOpen(item.id)}
      style={{ width: CARD_W, height: CARD_H }}
      className={`relative flex shrink-0 cursor-pointer flex-col overflow-hidden rounded-md border-2 bg-surface select-none ${selected ? 'border-accent bg-accent-soft' : tone} ${cursor ? 'outline-[3px] outline-offset-1 outline-focus' : ''}`}
    >
      <div className="relative h-[148px] shrink-0 bg-surface2">
        <img src={imageUrl.thumb(item.id)} alt={item.filename} loading="lazy" decoding="async" draggable={false} className="h-full w-full object-contain" />
        <div className="absolute top-1 left-1 flex max-w-[150px] flex-wrap gap-1">
          <FlagBadges item={item} />
        </div>
        {selected && <span aria-hidden className="absolute top-1 right-1 flex h-5 w-5 items-center justify-center rounded-full bg-accent text-xs font-bold text-accent-fg">✓</span>}
      </div>
      <div className="min-h-0 flex-1 px-2 py-1">
        {top ? (
          <>
            <div className={`truncate font-semibold ${item.stale ? 'text-muted' : ''}`} title={top.path}>
              {top.path}
            </div>
            <div className="flex items-center gap-1 text-xs">
              <span className={`font-bold tnum ${item.stale ? 'text-muted' : top.score >= 0.8 ? 'text-ok' : top.score >= 0.5 ? 'text-fg' : 'text-warn'}`}>{(top.score * 100).toFixed(1)}%</span>
              {(item.candidates?.length ?? 0) > 1 && <span className="text-muted">ほか {(item.candidates?.length ?? 1) - 1} 件</span>}
            </div>
          </>
        ) : (
          <div className="text-muted">未分類</div>
        )}
        <div className="truncate text-[11px] text-muted" title={item.filename}>
          {item.filename}
        </div>
      </div>
    </div>
  );
});
