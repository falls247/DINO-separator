import { useQueryClient } from '@tanstack/react-query';
import { useVirtualizer } from '@tanstack/react-virtual';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { ApiError, api, errorMessage } from '../../api/client';
import { qk, useInboxList, useLatestJob, useModels, useSettings, useTree } from '../../api/queries';
import { isTerminal, type InboxItem, type InboxSort, type ItemFlag, type ItemStatus } from '../../api/types';
import { ConfirmDialog } from '../../components/Dialog';
import { FolderPicker } from '../../components/FolderPicker';
import { Badge, Button, inputCls, ProgressBar } from '../../components/ui';
import { useDebounced } from '../../hooks/useDebounced';
import { useElementWidth } from '../../hooks/useElementWidth';
import { CancelJobButton, isCancelled } from '../../components/CancelJobButton';
import { LastJobResult } from '../../components/LastJobResult';
import { ProgressFacts } from '../../components/ProgressFacts';
import { useJob } from '../../hooks/useJob';
import { toast, useToasts, useUi } from '../../stores';
import { CandidatePanel, type PanelActions } from './CandidatePanel';
import { DetailOverlay } from './DetailOverlay';
import { buildRows, flatOrder, neighbour, type Row } from './grid';
import { CARD_H, CARD_W, FlagBadges, GAP, ItemCard } from './ItemCard';
import { resolveKey } from './keymap';
import { EMPTY_SEL, extendSel, pruneSel, selectAllSel, selectOnly, targetIds, toggleSel, useSelection } from './selection';
import { useInboxActions, type ActionKind } from './useInboxActions';
import { useUpload } from './useUpload';
import { imageUrl } from '../../api/client';

const TABS: { status: ItemStatus; label: string; hint: string }[] = [
  { status: 'predicted', label: '要確認', hint: '分類済み' },
  { status: 'held', label: '保留', hint: '' },
  { status: 'unclassified', label: '未分類', hint: '' },
];

const EMPTY_TEXT: Record<ItemStatus, string> = {
  predicted: '要確認の画像はない。画像を追加して「分類を実行」する。',
  held: '保留中の画像はない。',
  unclassified: '未分類の画像はない。画像をアップロードするか、temp フォルダを再読み込みする。',
};

interface PendingConfirm {
  title: string;
  lines: string[];
  label: string;
  run: () => void;
}

export function InboxPage() {
  const navigate = useNavigate();
  const qc = useQueryClient();
  const settings = useSettings();
  const tree = useTree();
  const models = useModels();

  const [tab, setTab] = useState<ItemStatus>('predicted');
  const [flag, setFlag] = useState<ItemFlag | ''>('');
  const [target, setTarget] = useState('');
  const [minPct, setMinPct] = useState('');
  const [maxPct, setMaxPct] = useState('');
  const [sort, setSort] = useState<InboxSort>('score_desc');
  const [grouped, setGrouped] = useState(false);
  const [bulkPct, setBulkPct] = useState('90');
  const [detail, setDetail] = useState(false);
  const [picker, setPicker] = useState<string[] | null>(null);
  const [confirm, setConfirm] = useState<PendingConfirm | null>(null);
  const [dragging, setDragging] = useState(false);
  const [untrained, setUntrained] = useState(false);
  const dragDepth = useRef(0);
  const fileInput = useRef<HTMLInputElement>(null);
  const scrollRef = useRef<HTMLDivElement>(null);

  const dMin = useDebounced(minPct);
  const dMax = useDebounced(maxPct);
  const pageSize = settings.data?.settings.ui.page_size;
  const topK = settings.data?.settings.classifier.top_k ?? 3;
  const unknownConfigured = !!settings.data?.settings.paths.unknown_dest;

  const query = useMemo(
    () => ({
      status: tab,
      flag: flag || undefined,
      target: target || undefined,
      min_score: dMin !== '' && Number.isFinite(Number(dMin)) ? Number(dMin) / 100 : undefined,
      max_score: dMax !== '' && Number.isFinite(Number(dMax)) ? Number(dMax) / 100 : undefined,
      sort,
      page_size: pageSize,
    }),
    [tab, flag, target, dMin, dMax, sort, pageSize],
  );
  const list = useInboxList(query, settings.isSuccess);
  const { hasNextPage, isFetchingNextPage, fetchNextPage } = list;

  // 仮想化するのは描画だけ。一括操作・全選択のため、全ページを先に読み込む。
  useEffect(() => {
    if (hasNextPage && !isFetchingNextPage) void fetchNextPage();
  }, [hasNextPage, isFetchingNextPage, fetchNextPage]);

  const items = useMemo(() => {
    const seen = new Set<string>();
    const out: InboxItem[] = [];
    for (const p of list.data?.pages ?? []) {
      for (const it of p.items) {
        if (!seen.has(it.id)) {
          seen.add(it.id);
          out.push(it);
        }
      }
    }
    return out;
  }, [list.data]);
  const total = list.data?.pages.at(-1)?.total ?? 0;
  const lastCounts = useRef({ unclassified: 0, predicted: 0, held: 0 });
  const counts = list.data?.pages[0]?.counts ?? lastCounts.current;
  lastCounts.current = counts;
  // 開いた直後だけ、要確認が空なら件数のあるタブへ移る（学習後は全件が未分類に戻るため）
  const autoTabbed = useRef(false);
  useEffect(() => {
    if (autoTabbed.current || !list.data) return;
    autoTabbed.current = true;
    const c = list.data.pages[0]?.counts;
    if (c && c[tab] === 0) {
      const next = TABS.find((t) => c[t.status] > 0);
      if (next) setTab(next.status);
    }
  }, [list.data, tab]);
  const loadingAll = list.isFetching && (list.isPending || hasNextPage || isFetchingNextPage);

  const width = useElementWidth(scrollRef);
  const columns = Math.max(1, Math.floor((width - 24 + GAP) / (CARD_W + GAP)));
  const rows = useMemo(() => buildRows(items, columns, grouped), [items, columns, grouped]);
  const order = useMemo(() => flatOrder(rows), [rows]);
  const byId = useMemo(() => new Map(items.map((i) => [i.id, i])), [items]);

  const sel = useSelection();
  const selRef = useRef(sel);
  selRef.current = sel;

  // 一覧から消えた項目を選択から外す。カーソルが消えたら先頭へ。
  useEffect(() => {
    if (list.isFetching && items.length === 0) return;
    const next = pruneSel(selRef.current, new Set(order), order[0] ?? null);
    if (next !== selRef.current) useSelection.getState().set(next);
  }, [order, list.isFetching, items.length]);
  useEffect(() => {
    if (!sel.cursorId && order[0]) useSelection.getState().set(selectOnly(order[0]));
  }, [sel.cursorId, order]);
  useEffect(() => {
    // ナビのリンクから来た直後でも、Enter・Space が選別の操作として働くようにする
    (document.activeElement as HTMLElement | null)?.blur?.();
    return () => useSelection.getState().set(EMPTY_SEL);
  }, []);

  const { run, undoLast, refetchActive } = useInboxActions(() => ({ byId, order }));

  const upload = useUpload(useCallback(() => setTab('unclassified'), []));

  /* ---------- 分類ジョブ ---------- */
  const classifyJobId = useUi((s) => s.jobs.classify);
  const setJob = useUi((s) => s.setJob);
  const latestClassify = useLatestJob('classify');
  const [dismissedJob, setDismissedJob] = useState<string | null>(null);
  const { job: classifyJob, via } = useJob(classifyJobId, (j) => {
    setJob('classify', null);
    void qc.invalidateQueries({ queryKey: qk.inbox });
    void qc.refetchQueries({ queryKey: qk.inbox, type: 'active' });
    if (j.state === 'succeeded') {
      const n = (j.result as { n_classified?: number } | null)?.n_classified ?? 0;
      toast.success(`${n} 件を分類した`);
      setTab((t) => (t === 'unclassified' ? 'predicted' : t));
    } else if (isCancelled(j)) toast.info('分類を中止した。済んだ項目の分類結果は残る');
    else toast.error(`分類に失敗した：${j.error?.message ?? ''}`);
  });

  const startClassify = async (ids: string[] | null) => {
    try {
      const r = await api.startClassify(ids);
      setUntrained(false);
      setJob('classify', r.job_id);
    } catch (e) {
      if (e instanceof ApiError && e.code === 'MODEL_NOT_READY') setUntrained(true);
      else toast.error(`分類を開始できなかった：${errorMessage(e)}`);
    }
  };

  const noModel = untrained || (models.isSuccess && !models.data.some((m) => m.active && m.usable));

  /* ---------- 操作 ---------- */
  const act = useCallback(
    (kind: ActionKind, opts: { index?: number; path?: string; ids?: string[] } = {}) => {
      const ids = opts.ids ?? targetIds(selRef.current, order);
      if (ids.length === 0) return;
      if (kind === 'save_unknown' && !unknownConfigured) {
        useToasts.getState().push({ kind: 'info', text: '該当なし保存先が未設定。設定画面で指定する', actionLabel: '設定を開く', onAction: () => navigate('/settings') }, 8000);
        return;
      }
      const dest = (it: InboxItem) => opts.path ?? it.candidates?.[opts.index ?? 0]?.path ?? null;
      const exec = () => void run({ kind, ids, dest: kind === 'save' ? dest : undefined });
      if (kind === 'save' && opts.path === undefined && ids.every((id) => !dest(byId.get(id) as InboxItem))) {
        toast.info('保存先の候補がない。分類を実行するか、F でフォルダを選ぶ');
        return;
      }
      if ((kind === 'save' || kind === 'save_unknown') && ids.length >= 2) {
        const dst = kind === 'save_unknown' ? '該当なしフォルダ' : opts.path ? opts.path : `各画像の${(opts.index ?? 0) + 1}番目の候補`;
        setConfirm({ title: `${ids.length} 件を保存する`, lines: [`${ids.length} 件を「${dst}」へ移動する。`, '保存後は通知または履歴画面から取り消せる。'], label: `${ids.length} 件を保存`, run: exec });
        return;
      }
      exec();
    },
    [order, unknownConfigured, run, byId, navigate],
  );

  const toggleHold = useCallback(() => {
    const ids = targetIds(selRef.current, order);
    if (ids.length === 0) return;
    const allHeld = ids.every((id) => byId.get(id)?.status === 'held');
    act(allHeld ? 'unhold' : 'hold', { ids });
  }, [order, byId, act]);

  const bulkSave = () => {
    const threshold = Number(bulkPct) / 100;
    if (!Number.isFinite(threshold) || threshold <= 0 || threshold > 1) {
      toast.error('スコアは 1〜100 で指定する');
      return;
    }
    const ids = order.filter((id) => {
      const it = byId.get(id);
      const c = it?.candidates?.[0];
      return it && c && c.score >= threshold && !(it.flags ?? []).length && !it.stale && it.status === 'predicted';
    });
    if (ids.length === 0) {
      toast.info(`スコアが ${bulkPct}% 以上で、フラグのない要確認の画像はない`);
      return;
    }
    setConfirm({
      title: `スコア ${bulkPct}% 以上をまとめて保存`,
      lines: [`${ids.length} 件を各自の第1候補へ移動する。`, '対象：要確認のうち、該当なし・混在の疑いのフラグがなく、結果が古くないもの。', '保存後は通知または履歴画面から取り消せる。'],
      label: `${ids.length} 件を保存`,
      run: () => void run({ kind: 'save', ids, dest: (it) => it.candidates?.[0]?.path ?? null }),
    });
  };

  const cursorItem = sel.cursorId ? byId.get(sel.cursorId) : undefined;
  const panelActions: PanelActions = useMemo(
    () => ({
      save: (index) => act('save', { index, ids: selRef.current.cursorId ? targetIds(selRef.current, order) : [] }),
      saveUnknown: () => act('save_unknown'),
      hold: toggleHold,
      openPicker: () => {
        const ids = targetIds(selRef.current, order);
        if (ids.length) setPicker(ids);
      },
    }),
    [act, toggleHold, order],
  );

  /* ---------- キーボード ---------- */
  const keyRef = useRef<(e: KeyboardEvent) => void>(() => undefined);
  keyRef.current = (e: KeyboardEvent) => {
    if (e.defaultPrevented || e.isComposing || useUi.getState().modalCount > 0) return;
    const t = e.target as HTMLElement | null;
    if (t && (/^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName) || t.isContentEditable)) return;
    const cmd = resolveKey(e);
    if (!cmd) return;
    // フォーカス中のボタン・リンクの Enter / Space はそのボタンの操作を優先する
    if (t && /^(BUTTON|A|SUMMARY)$/.test(t.tagName) && (e.key === 'Enter' || e.key === ' ')) return;
    e.preventDefault();
    const s = selRef.current;
    switch (cmd.type) {
      case 'move': {
        if (!s.cursorId) {
          if (order[0]) useSelection.getState().set(selectOnly(order[0]));
          return;
        }
        const to = neighbour(rows, s.cursorId, cmd.dir);
        if (to) useSelection.getState().set(cmd.extend ? extendSel(s, to, order) : selectOnly(to));
        return;
      }
      case 'save':
        if (e.repeat) return;
        if (cmd.index >= topK) return;
        act('save', { index: cmd.index });
        return;
      case 'hold':
        if (!e.repeat) toggleHold();
        return;
      case 'saveUnknown':
        if (!e.repeat) act('save_unknown');
        return;
      case 'openPicker': {
        const ids = targetIds(s, order);
        if (ids.length) setPicker(ids);
        return;
      }
      case 'undo':
        if (!e.repeat) undoLast();
        return;
      case 'toggleDetail':
        if (s.cursorId) setDetail((d) => !d);
        return;
      case 'selectAll':
        useSelection.getState().set(selectAllSel(s, order));
        return;
      case 'toggleSelect':
        if (s.cursorId) useSelection.getState().set(toggleSel(s, s.cursorId));
        return;
      case 'escape':
        if (detail) setDetail(false);
        else if (s.selected.size > 1 && s.cursorId) useSelection.getState().set(selectOnly(s.cursorId));
        return;
    }
  };
  useEffect(() => {
    const h = (e: KeyboardEvent) => keyRef.current(e);
    window.addEventListener('keydown', h);
    return () => window.removeEventListener('keydown', h);
  }, []);

  /* ---------- 仮想化 ---------- */
  const rowIndexById = useMemo(() => {
    const m = new Map<string, number>();
    rows.forEach((r, i) => r.kind === 'items' && r.items.forEach((it) => m.set(it.id, i)));
    return m;
  }, [rows]);
  const virtualizer = useVirtualizer({
    count: rows.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: (i) => (rows[i]?.kind === 'header' ? 36 : CARD_H + GAP),
    overscan: 4,
    getItemKey: (i) => rows[i]?.key ?? i,
  });
  useEffect(() => {
    if (!sel.cursorId) return;
    const idx = rowIndexById.get(sel.cursorId);
    if (idx !== undefined) virtualizer.scrollToIndex(idx, { align: 'auto' });
  }, [sel.cursorId, rowIndexById, virtualizer]);

  const onCardClick = useCallback(
    (id: string, e: React.MouseEvent) => {
      const s = selRef.current;
      if (e.shiftKey) useSelection.getState().set(extendSel(s, id, order));
      else if (e.ctrlKey || e.metaKey) useSelection.getState().set(toggleSel(s, id));
      else useSelection.getState().set(selectOnly(id));
    },
    [order],
  );
  const onOpen = useCallback((id: string) => {
    useSelection.getState().set(selectOnly(id));
    setDetail(true);
  }, []);

  // 画面内のボタンを押したあとフォーカスを外し、Enter・Space が選別のホットキーとして働くようにする
  const blurAfterClick = (e: React.MouseEvent) => {
    const b = (e.target as HTMLElement).closest('button');
    if (b) setTimeout(() => b.blur(), 0);
  };

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    dragDepth.current = 0;
    setDragging(false);
    void upload.upload([...e.dataTransfer.files]);
  };
  const hasFiles = (e: React.DragEvent) => [...e.dataTransfer.types].includes('Files');

  const targets = tree.data?.root.children ?? [];
  const selCount = sel.selected.size;
  const detailIdx = sel.cursorId ? order.indexOf(sel.cursorId) : -1;
  const hasStale = items.some((i) => i.stale);

  return (
    <div
      className="relative flex h-full flex-col"
      onClick={blurAfterClick}
      onDragEnter={(e) => {
        if (!hasFiles(e)) return;
        dragDepth.current++;
        setDragging(true);
      }}
      onDragOver={(e) => hasFiles(e) && e.preventDefault()}
      onDragLeave={() => {
        dragDepth.current = Math.max(0, dragDepth.current - 1);
        if (dragDepth.current === 0) setDragging(false);
      }}
      onDrop={onDrop}
    >
      {/* 投入・分類 */}
      <div className="border-b border-border bg-surface px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <h1 className="mr-2 text-lg font-bold">受信箱・選別</h1>
          <input ref={fileInput} type="file" multiple accept="image/*" className="sr-only" aria-label="画像を選んでアップロード" data-testid="upload-input" onChange={(e) => { void upload.upload([...(e.target.files ?? [])]); e.target.value = ''; }} />
          <Button onClick={() => fileInput.current?.click()}>画像をアップロード</Button>
          <Button
            onClick={async () => {
              try {
                const r = await api.rescan();
                toast.info(`temp フォルダを再読み込みした（追加 ${r.added} 件、削除 ${r.removed} 件。計 ${r.total.toLocaleString()} 件）`);
                await refetchActive();
              } catch (e) {
                toast.error(`再読み込みに失敗した：${errorMessage(e)}`);
              }
            }}
          >
            temp フォルダを再読み込み
          </Button>
          <span className="mx-1 h-5 w-px bg-border" />
          <Button variant="primary" disabled={!!classifyJobId || counts.unclassified === 0 || noModel} onClick={() => void startClassify(null)}>
            分類を実行（未分類 {counts.unclassified.toLocaleString()} 件）
          </Button>
          <Button disabled={!!classifyJobId || selCount === 0 || noModel} onClick={() => void startClassify([...sel.selected])}>
            選択した {selCount} 件のみ分類
          </Button>
          <span className="ml-auto text-xs text-muted">ドラッグ＆ドロップでも追加できる</span>
        </div>

        {noModel && (
          <div role="alert" className="mt-2 rounded-md border border-warn bg-warn-soft px-3 py-1.5 text-warn">
            分類器が未学習（使える版がない）。<Link to="/training" className="font-semibold underline">学習画面</Link>で学習してから分類する。
          </div>
        )}
        {classifyJob && (
          <div className="mt-2 max-w-xl">
            <ProgressBar done={classifyJob.progress.done} total={classifyJob.progress.total} label={`分類中（${via === 'sse' ? 'SSE' : via === 'poll' ? 'ポーリング' : '接続中'}）`} />
            <div className="mt-1 flex items-start justify-between gap-3">
              <ProgressFacts progress={classifyJob.progress} />
              {!isTerminal(classifyJob) && <CancelJobButton job={classifyJob} />}
            </div>
          </div>
        )}
        {!classifyJobId && !classifyJob && latestClassify.data && latestClassify.data.id !== dismissedJob && (
          <div className="max-w-xl">
            <LastJobResult job={latestClassify.data} onDismiss={() => setDismissedJob(latestClassify.data?.id ?? null)} />
          </div>
        )}
        {upload.state && (
          <div className="mt-2 max-w-xl rounded-md border border-border p-2" aria-live="polite">
            <ProgressBar done={upload.state.done} total={upload.state.total} label={upload.state.running ? 'アップロード中' : 'アップロード完了'} />
            {upload.state.failures.length > 0 && (
              <ul className="mt-1 max-h-24 list-disc overflow-auto pl-5 text-xs text-danger">
                {upload.state.failures.map((f, i) => (
                  <li key={i}>{f.filename}：{f.message}</li>
                ))}
              </ul>
            )}
            {!upload.state.running && <Button className="mt-1 !py-0.5 text-xs" onClick={upload.dismiss}>閉じる</Button>}
          </div>
        )}
      </div>

      {/* タブ・絞り込み */}
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 border-b border-border bg-surface px-4 py-1.5">
        <div role="tablist" aria-label="状態" className="flex gap-1">
          {TABS.map((t) => (
            <button key={t.status} role="tab" aria-selected={tab === t.status} type="button" onClick={() => setTab(t.status)} className={`rounded-md px-3 py-1 font-semibold ${tab === t.status ? 'bg-accent text-accent-fg' : 'text-fg hover:bg-surface2'}`}>
              {t.label} <span className="tnum opacity-80">{counts[t.status].toLocaleString()}</span>
            </button>
          ))}
        </div>
        <label className="flex items-center gap-1 text-xs">フラグ
          <select aria-label="フラグで絞り込み" className={inputCls} value={flag} onChange={(e) => setFlag(e.target.value as ItemFlag | '')}>
            <option value="">すべて</option>
            <option value="unknown">該当なし</option>
            <option value="mixed">混在の疑い</option>
          </select>
        </label>
        <label className="flex items-center gap-1 text-xs">分類対象
          <select aria-label="分類対象で絞り込み" className={`${inputCls} max-w-36`} value={target} onChange={(e) => setTarget(e.target.value)}>
            <option value="">すべて</option>
            {targets.filter((t) => !t.is_unknown_dest).map((t) => <option key={t.path} value={t.path}>{t.name}</option>)}
          </select>
        </label>
        <label className="flex items-center gap-1 text-xs">スコア
          <input aria-label="スコア下限（%）" type="number" min={0} max={100} placeholder="0" className={`${inputCls} w-14 tnum`} value={minPct} onChange={(e) => setMinPct(e.target.value)} />〜
          <input aria-label="スコア上限（%）" type="number" min={0} max={100} placeholder="100" className={`${inputCls} w-14 tnum`} value={maxPct} onChange={(e) => setMaxPct(e.target.value)} />%
        </label>
        <label className="flex items-center gap-1 text-xs">並び順
          <select aria-label="並び替え" className={inputCls} value={sort} onChange={(e) => setSort(e.target.value as InboxSort)}>
            <option value="score_desc">スコアが高い順</option>
            <option value="score_asc">スコアが低い順</option>
            <option value="filename_asc">ファイル名順</option>
            <option value="filename_desc">ファイル名の逆順</option>
          </select>
        </label>
        <label className="flex items-center gap-1 text-xs">
          <input type="checkbox" checked={grouped} onChange={(e) => setGrouped(e.target.checked)} /> 分類対象ごとにまとめて表示
        </label>
        {tab === 'predicted' && (
          <span className="ml-auto flex items-center gap-1 text-xs">
            スコア
            <input aria-label="まとめて保存するスコア（%）" type="number" min={1} max={100} className={`${inputCls} w-14 tnum`} value={bulkPct} onChange={(e) => setBulkPct(e.target.value)} />
            % 以上を
            <Button className="!py-0.5" disabled={loadingAll} onClick={bulkSave}>まとめて保存</Button>
          </span>
        )}
      </div>

      {selCount > 1 && (
        <div className="flex items-center gap-2 border-b border-accent bg-accent-soft px-4 py-1.5" role="status">
          <strong className="tnum">{selCount} 件を選択中</strong>
          <Button className="!py-0.5" variant="primary" onClick={() => act('save', { index: 0 })}>第1候補で一括保存 <kbd>Enter</kbd></Button>
          <Button className="!py-0.5" onClick={toggleHold}>保留 / 解除 <kbd>H</kbd></Button>
          <Button className="!py-0.5" onClick={() => act('save_unknown')}>該当なしフォルダへ <kbd>U</kbd></Button>
          <Button className="!py-0.5" onClick={() => setPicker(targetIds(sel, order))}>フォルダを選ぶ <kbd>F</kbd></Button>
          <Button className="!py-0.5" onClick={() => cursorItem && useSelection.getState().set(selectOnly(cursorItem.id))}>選択解除 <kbd>Esc</kbd></Button>
        </div>
      )}

      <div className="flex min-h-0 flex-1">
        {/* グリッド */}
        <div className="relative min-w-0 flex-1">
          <div ref={scrollRef} className="h-full overflow-auto px-3" role="listbox" aria-multiselectable="true" aria-label="画像の一覧" aria-activedescendant={sel.cursorId ? `card-${sel.cursorId}` : undefined} tabIndex={-1} data-testid="grid">
            <div style={{ height: virtualizer.getTotalSize(), position: 'relative', width: '100%' }}>
              {virtualizer.getVirtualItems().map((v) => {
                const row = rows[v.index] as Row | undefined;
                if (!row) return null;
                return (
                  <div key={v.key} data-index={v.index} ref={virtualizer.measureElement} style={{ position: 'absolute', top: 0, left: 0, width: '100%', transform: `translateY(${v.start}px)` }}>
                    {row.kind === 'header' ? (
                      <div className="flex items-end gap-2 pt-2 pb-1 font-bold">
                        {row.label}
                        <span className="text-xs font-normal text-muted tnum">{row.count.toLocaleString()} 件</span>
                      </div>
                    ) : (
                      <div className="flex" style={{ gap: GAP, paddingTop: GAP / 2, paddingBottom: GAP / 2 }}>
                        {row.items.map((it) => (
                          <ItemCard key={it.id} item={it} cursor={sel.cursorId === it.id} selected={sel.selected.has(it.id)} onClick={onCardClick} onOpen={onOpen} />
                        ))}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
          {list.error && <div className="absolute inset-x-4 top-3"><div role="alert" className="rounded-md border border-danger bg-danger-soft px-3 py-2 text-danger">一覧を読み込めない：{errorMessage(list.error)} <Button className="ml-2 !py-0.5" onClick={() => void list.refetch()}>再試行</Button></div></div>}
          {!list.error && items.length === 0 && !list.isPending && (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center p-8 text-center text-muted">{EMPTY_TEXT[tab]}</div>
          )}
          {list.isPending && settings.isSuccess && <div className="pointer-events-none absolute inset-0 flex items-center justify-center text-muted">読み込み中…</div>}
          <div className="pointer-events-none absolute right-5 bottom-2 rounded bg-surface/90 px-2 py-0.5 text-xs text-muted tnum shadow">
            {items.length.toLocaleString()} / {total.toLocaleString()} 件{loadingAll ? '（読み込み中…）' : ''}
          </div>
        </div>

        {/* 選択中の画像 */}
        <aside className="w-[300px] shrink-0 overflow-auto border-l border-border bg-surface p-3" aria-label="選択中の画像">
          {hasStale && tab === 'unclassified' && (
            <div className="mb-3 rounded-md border border-danger bg-danger-soft px-2.5 py-1.5 text-xs text-danger">分類器の版が変わったため、以前の結果は古い。「分類を実行」で再分類する。</div>
          )}
          {cursorItem ? (
            <>
              <div className="mb-2 flex h-44 items-center justify-center rounded-md bg-surface2">
                <img src={imageUrl.thumb(cursorItem)} alt={cursorItem.filename} className="max-h-full max-w-full object-contain" />
              </div>
              <div className="mb-1 truncate font-bold" title={cursorItem.filename}>{cursorItem.filename}</div>
              <div className="mb-2 flex flex-wrap items-center gap-1 text-xs text-muted tnum">
                {cursorItem.width}×{cursorItem.height}・{(cursorItem.size_bytes / 1024).toFixed(0)} KB
                <FlagBadges item={cursorItem} />
                {cursorItem.model_version != null && <Badge>版 {cursorItem.model_version}</Badge>}
              </div>
              <CandidatePanel item={cursorItem} count={topK} unknownConfigured={unknownConfigured} actions={panelActions} />
            </>
          ) : (
            <p className="text-muted">画像を選ぶと、候補と操作がここに出る。</p>
          )}
          <div className="mt-4 border-t border-border pt-2 text-xs text-muted">
            <button type="button" className="underline" onClick={() => useUi.getState().setHelpOpen(true)}>キーボード操作の一覧（?）</button>
          </div>
        </aside>
      </div>

      {dragging && (
        <div className="pointer-events-none absolute inset-0 z-30 flex items-center justify-center border-4 border-dashed border-accent bg-accent-soft/80 text-lg font-bold text-accent">ここにドロップして temp へ追加</div>
      )}

      {detail && cursorItem && (
        <DetailOverlay item={cursorItem} count={topK} unknownConfigured={unknownConfigured} actions={panelActions} onClose={() => setDetail(false)} position={`${detailIdx + 1} / ${order.length}`} />
      )}

      {picker && (
        <FolderPicker
          title={picker.length > 1 ? `${picker.length} 件の保存先を選ぶ` : '保存先のフォルダを選ぶ'}
          initialPath={byId.get(picker[0] ?? '')?.candidates?.[0]?.path}
          onClose={() => setPicker(null)}
          onPick={(path) => {
            const ids = picker;
            setPicker(null);
            act('save', { path, ids });
          }}
        />
      )}
      {confirm && (
        <ConfirmDialog title={confirm.title} confirmLabel={confirm.label} onCancel={() => setConfirm(null)} onConfirm={() => { const c = confirm; setConfirm(null); c.run(); }}>
          {confirm.lines.map((l) => <p key={l}>{l}</p>)}
        </ConfirmDialog>
      )}
    </div>
  );
}
