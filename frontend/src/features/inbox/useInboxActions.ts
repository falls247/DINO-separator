import { useQueryClient, type InfiniteData, type QueryClient } from '@tanstack/react-query';
import { useCallback, useRef } from 'react';
import { create } from 'zustand';
import { api, errorMessage } from '../../api/client';
import { qk } from '../../api/queries';
import type { InboxItem, InboxList, ItemAction, ItemStatus } from '../../api/types';
import { toast, useToasts } from '../../stores';
import { nextCursorAfter } from './grid';
import { selectOnly, useSelection } from './selection';

export type ActionKind = 'save' | 'save_unknown' | 'hold' | 'unhold';

export interface ActionRequest {
  kind: ActionKind;
  ids: string[];
  /** 保存先の決め方。null を返した画像はスキップする（候補が足りないなど）。 */
  dest?: (it: InboxItem) => string | null;
}

export interface UndoEntry {
  label: string;
  run: () => Promise<void>;
}

interface UndoStack {
  stack: UndoEntry[];
  push: (e: UndoEntry) => void;
  remove: (e: UndoEntry) => void;
}

/** Ctrl+Z 用の取り消しスタック（このブラウザセッション内のみ。永続的な取り消しは履歴画面）。 */
export const useUndoStack = create<UndoStack>((set) => ({
  stack: [],
  push: (e) => set((s) => ({ stack: [...s.stack.slice(-49), e] })),
  remove: (e) => set((s) => ({ stack: s.stack.filter((x) => x !== e) })),
}));

type Pages = InfiniteData<InboxList>;
const LIST_KEY = [...qk.inbox, 'list'] as const;

/** 画面の一覧キャッシュから項目を取り除き、件数を合わせる（楽観的更新）。 */
export function applyOptimistic(qc: QueryClient, ids: ReadonlySet<string>, toStatus: (it: InboxItem) => ItemStatus | null): void {
  const found = new Map<string, InboxItem>();
  for (const [, data] of qc.getQueriesData<Pages>({ queryKey: LIST_KEY })) {
    for (const p of data?.pages ?? []) for (const it of p.items) if (ids.has(it.id)) found.set(it.id, it);
  }
  if (found.size === 0) return;
  const delta: Record<ItemStatus, number> = { unclassified: 0, predicted: 0, held: 0 };
  for (const it of found.values()) {
    delta[it.status]--;
    const to = toStatus(it);
    if (to) delta[to]++;
  }
  qc.setQueriesData<Pages>({ queryKey: LIST_KEY }, (old) => {
    if (!old) return old;
    const removedHere = countRemovedInQuery(old, ids);
    return {
      ...old,
      pages: old.pages.map((p) => ({
        ...p,
        items: p.items.filter((i) => !ids.has(i.id)),
        total: p.total - removedHere,
        counts: { unclassified: p.counts.unclassified + delta.unclassified, predicted: p.counts.predicted + delta.predicted, held: p.counts.held + delta.held },
      })),
    };
  });
}

function countRemovedInQuery(data: Pages, ids: ReadonlySet<string>): number {
  let n = 0;
  for (const p of data.pages) for (const it of p.items) if (ids.has(it.id)) n++;
  return n;
}

export interface ActionCtx {
  byId: ReadonlyMap<string, InboxItem>;
  order: readonly string[];
}

/** 実行中の操作。Ctrl+Z は、結果（操作 ID）が揃ってから取り消す。 */
let inflight: Promise<unknown> = Promise.resolve();

export function useInboxActions(getCtx: () => ActionCtx) {
  const qc = useQueryClient();
  const ctxRef = useRef(getCtx);
  ctxRef.current = getCtx;

  const refetchActive = useCallback(() => qc.refetchQueries({ queryKey: qk.inbox, type: 'active' }), [qc]);

  const undoOperations = useCallback(
    async (opIds: string[], restoredIds: string[]) => {
      const errors: string[] = [];
      let ok = 0;
      for (const id of opIds) {
        try {
          await api.undo(id);
          ok++;
        } catch (e) {
          errors.push(errorMessage(e));
        }
      }
      void qc.invalidateQueries({ queryKey: qk.tree });
      void qc.invalidateQueries({ queryKey: qk.trainSummary });
      void qc.invalidateQueries({ queryKey: qk.operations });
      await refetchActive();
      const first = restoredIds[0];
      if (first && ok > 0) useSelection.getState().set(selectOnly(first));
      if (errors.length) toast.error(`${errors.length} 件は取り消せなかった`, errors.slice(0, 5));
      if (ok) toast.success(`${ok} 件の保存を取り消した`);
    },
    [qc, refetchActive],
  );

  const runInner = useCallback(
    async (req: ActionRequest): Promise<void> => {
      const { byId, order } = ctxRef.current();
      const targets = req.ids.map((id) => byId.get(id)).filter((x): x is InboxItem => !!x);
      const actions: ItemAction[] = [];
      const skipped: string[] = [];
      for (const it of targets) {
        if (req.kind === 'save') {
          const dest = req.dest?.(it) ?? null;
          if (!dest) skipped.push(it.filename);
          else actions.push({ item_id: it.id, type: 'save', dest_path: dest });
        } else {
          actions.push({ item_id: it.id, type: req.kind });
        }
      }
      if (skipped.length) toast.info(`保存先の候補がない画像を ${skipped.length} 件スキップした`, skipped.slice(0, 5));
      if (actions.length === 0) return;

      const acted = new Set(actions.map((a) => a.item_id));
      const prevStatus = new Map(targets.filter((t) => acted.has(t.id)).map((t) => [t.id, t.status] as const));
      const toStatus = (it: InboxItem): ItemStatus | null => {
        if (req.kind === 'hold') return 'held';
        if (req.kind === 'unhold') return it.candidates?.length && !it.stale ? 'predicted' : 'unclassified';
        return null;
      };

      // 反映を先に行い、失敗したら一覧を取り直して元へ戻す。カーソルは次の画像へ進める。
      const lastActed = [...order].reverse().find((id) => acted.has(id)) ?? null;
      const cursor = useSelection.getState().cursorId;
      const next = nextCursorAfter(order as string[], acted, lastActed ?? cursor);
      applyOptimistic(qc, acted, toStatus);
      useSelection.getState().set(next ? selectOnly(next) : { cursorId: null, anchorId: null, selected: new Set() });

      let results;
      try {
        results = (await api.runActions(actions)).results;
      } catch (e) {
        toast.error(`操作に失敗した：${errorMessage(e)}`);
        await refetchActive();
        return;
      }
      const failed = results.filter((r) => !r.ok);
      const okIds = results.filter((r) => r.ok).map((r) => r.item_id);
      if (failed.length) {
        const detail = failed.map((f) => `${byId.get(f.item_id)?.filename ?? f.item_id}：${f.message ?? f.code ?? '失敗'}`);
        toast.error(`${failed.length} 件の操作に失敗した（${okIds.length} 件は成功）`, detail.slice(0, 8));
        await refetchActive();
      } else {
        // 他タブのキャッシュだけ古い扱いにする（表示中の一覧は楽観的更新のまま。全ページの再取得を避ける）
        void qc.invalidateQueries({ queryKey: qk.inbox, refetchType: 'none' });
      }
      if (okIds.length === 0) return;
      void qc.invalidateQueries({ queryKey: qk.operations });
      if (req.kind === 'save' || req.kind === 'save_unknown') {
        void qc.invalidateQueries({ queryKey: qk.tree, refetchType: 'none' });
        void qc.invalidateQueries({ queryKey: qk.trainSummary, refetchType: 'none' });
      }

      const undoStack = useUndoStack.getState();
      let entry: UndoEntry;
      let text: string;
      if (req.kind === 'save' || req.kind === 'save_unknown') {
        const opIds = results.filter((r) => r.ok && r.operation_id).map((r) => r.operation_id as string);
        const where = req.kind === 'save_unknown' ? '該当なしフォルダへ' : '';
        text = okIds.length === 1 ? `${byId.get(okIds[0] as string)?.filename ?? '1 件'} を${where}保存した` : `${okIds.length} 件を${where}保存した`;
        entry = { label: text, run: () => undoOperations(opIds, okIds) };
      } else {
        const wasHeld = req.kind === 'unhold';
        const revert: ItemAction[] = okIds
          .filter((id) => (wasHeld ? prevStatus.get(id) === 'held' : prevStatus.get(id) !== 'held'))
          .map((id) => ({ item_id: id, type: wasHeld ? 'hold' : 'unhold' }));
        text = `${okIds.length} 件を${wasHeld ? '保留解除' : '保留'}にした`;
        entry = {
          label: text,
          run: async () => {
            try {
              await api.runActions(revert);
            } catch (e) {
              toast.error(`元に戻せなかった：${errorMessage(e)}`);
            }
            await refetchActive();
            if (okIds[0]) useSelection.getState().set(selectOnly(okIds[0]));
          },
        };
      }
      undoStack.push(entry);
      useToasts.getState().push(
        {
          kind: 'success',
          text,
          actionLabel: '取り消し',
          onAction: () => {
            useUndoStack.getState().remove(entry);
            void entry.run();
          },
        },
        8000,
      );
    },
    [qc, refetchActive, undoOperations],
  );

  const run = useCallback(
    (req: ActionRequest): Promise<void> => {
      const p = runInner(req);
      inflight = Promise.all([inflight, p.catch(() => undefined)]);
      return p;
    },
    [runInner],
  );

  const undoLast = useCallback(() => {
    void inflight.then(() => {
      const st = useUndoStack.getState();
      const e = st.stack[st.stack.length - 1];
      if (!e) {
        toast.info('この画面で取り消せる操作がない（過去の保存は履歴画面から取り消せる）');
        return;
      }
      st.remove(e);
      void e.run();
    });
  }, []);

  return { run, undoLast, refetchActive };
}
