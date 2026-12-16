import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { createContext, useContext, useMemo, useState, type ReactNode } from 'react';
import { ExclusionsField, normalizeExcluded } from './ExclusionsField';
import { parseIssues, type Issues } from './issues';
import { api, ApiError, errorMessage, patchSettings } from '../../api/client';
import { qk, useSettings } from '../../api/queries';
import type { SettingsBody, SettingsResponse, TreeNode } from '../../api/types';
import { ConfirmDialog } from '../../components/Dialog';
import { Badge, Button, Card, ErrorNote, inputCls, PageHeader } from '../../components/ui';
import { toast, useUi } from '../../stores';

const IssueCtx = createContext<{ errors: Issues; warns: Issues }>({ errors: { byKey: {}, general: [] }, warns: { byKey: {}, general: [] } });

function Field({ label, hint, children, k }: { label: string; hint?: string; children: ReactNode; k?: string }) {
  const { errors, warns } = useContext(IssueCtx);
  const e = k ? (errors.byKey[k] ?? []) : [];
  const w = k ? (warns.byKey[k] ?? []) : [];
  return (
    <div className="grid grid-cols-[180px_minmax(0,1fr)] items-start gap-3 py-1.5">
      <span className="pt-1 font-medium">{label}</span>
      <div>
        {children}
        {hint && <p className="mt-0.5 text-xs text-muted">{hint}</p>}
        {e.map((m, i) => <p key={'e' + i} role="alert" data-testid="settings-error" className="mt-1 text-xs text-danger">{m}</p>)}
        {w.map((m, i) => <p key={'w' + i} data-testid="settings-warning" className="mt-1 text-xs text-warn">注意：{m}</p>)}
      </div>
    </div>
  );
}

function folderPaths(root: TreeNode): string[] {
  const out: string[] = [];
  const walk = (n: TreeNode) => {
    for (const c of n.children ?? []) {
      if (c.is_unknown_dest) continue;
      out.push(c.path);
      walk(c);
    }
  };
  walk(root);
  return out;
}

function NumInput({ label, value, onChange, min, max, step }: { label: string; value: number | undefined; onChange: (v: number) => void; min?: number; max?: number; step?: number }) {
  return (
    <input aria-label={label} type="number" className={`${inputCls} w-28 tnum`} value={value ?? ''} min={min} max={max} step={step} onChange={(e) => e.target.value !== '' && Number.isFinite(Number(e.target.value)) && onChange(Number(e.target.value))} />
  );
}

export function SettingsPage() {
  const qc = useQueryClient();
  const { data, error, refetch, isPending } = useSettings();
  const [draft, setDraft] = useState<SettingsBody | null>(null);
  const [confirm, setConfirm] = useState(false);
  const [fieldError, setFieldError] = useState<string | null>(null);
  const [last, setLast] = useState<{ at: number; res: SettingsResponse } | null>(null);
  const setTheme = useUi((s) => s.setTheme);
  // 対象外フォルダの入力候補。読み込みを待たずに入力できる（届いたら候補に出す）
  const tree = useQuery({ queryKey: qk.tree, queryFn: api.getTree, staleTime: 60_000 });
  const suggestions = useMemo(() => (tree.data ? folderPaths(tree.data.root) : undefined), [tree.data]);

  const server = data?.settings;
  const cur = draft ?? server;
  const dirty = draft !== null && JSON.stringify(draft) !== JSON.stringify(server);

  const save = useMutation({
    // 全置換 API。除外設定はライブラリ画面でも更新され得るため、この画面で変えていなければ保存直前の最新値を使う。
    mutationFn: (body: SettingsBody) => {
      const mine = normalizeExcluded(body.training.excluded ?? []);
      const changed = JSON.stringify(mine) !== JSON.stringify(normalizeExcluded(server?.training.excluded ?? []));
      return patchSettings((fresh) => ({ ...body, training: { ...fresh.training, excluded: changed ? mine : fresh.training.excluded } }));
    },
    onSuccess: (res) => {
      qc.setQueryData(qk.settings, res);
      void qc.invalidateQueries({ queryKey: qk.tree });
      void qc.invalidateQueries({ queryKey: qk.trainSummary });
      setTheme(res.settings.ui.theme ?? 'system');
      setDraft(null);
      setLast({ at: Date.now(), res });
      toast.success('設定を保存した（config.toml）');
      setFieldError(null);
    },
    onError: (e) => {
      if (e instanceof ApiError && e.code === 'INVALID_SETTINGS') setFieldError(e.message);
      toast.error(`保存できなかった：${errorMessage(e)}`);
    },
  });

  if (error) return <div className="p-5"><ErrorNote error={error} onRetry={() => void refetch()} /></div>;
  if (isPending || !cur || !server) return <div className="p-5 text-muted">読み込み中…</div>;

  const update = (fn: (s: SettingsBody) => SettingsBody) => setDraft(fn(structuredClone(cur)));
  const modelChanged = cur.extractor.model_id !== server.extractor.model_id || (cur.extractor.model_path ?? null) !== (server.extractor.model_path ?? null) || (cur.extractor.long_side ?? 0) !== (server.extractor.long_side ?? 0);
  const doSave = () => {
    setFieldError(null);
    save.mutate(cur);
  };
  const warnings = data.warnings ?? [];
  const errors = parseIssues(fieldError ? [fieldError] : []);
  const warns = parseIssues(warnings);
  const c = cur.classifier;

  return (
    <div className="h-full overflow-auto p-5">
      <PageHeader title="設定" sub="画面からの変更はすべて config.toml に保存される。">
        {dirty && <Badge tone="warn">未保存の変更あり</Badge>}
        <Button disabled={!dirty || save.isPending} onClick={() => setDraft(null)}>変更を破棄</Button>
        <Button variant="primary" disabled={!dirty || save.isPending} onClick={() => (modelChanged ? setConfirm(true) : doSave())}>
          {save.isPending ? '保存中…' : '保存'}
        </Button>
      </PageHeader>

      <div className="mb-4 rounded-md border border-border bg-surface px-3 py-2 text-xs text-muted">
        保存先：<span className="font-mono text-fg" data-testid="config-path">{data.config_path}</span>
        <span className="ml-3">手で編集した場合も、この画面を開くたびに最新の内容を取得する。</span>
      </div>
      {errors.general.length > 0 && (
        <div role="alert" data-testid="settings-error-general" className="mb-4 rounded-md border border-danger bg-danger-soft px-3 py-2 text-danger">
          <div className="font-bold">保存できなかった</div>
          <ul className="list-disc pl-5">{errors.general.map((w, i) => <li key={i}>{w}</li>)}</ul>
        </div>
      )}
      {warns.general.length > 0 && (
        <div className="mb-4 rounded-md border border-warn bg-warn-soft px-3 py-2 text-warn">
          <div className="font-bold">config.toml の警告</div>
          <ul className="list-disc pl-5">{warns.general.map((w, i) => <li key={i}>{w}</li>)}</ul>
        </div>
      )}
      {last?.res.requires_reextract && (
        <div role="alert" className="mb-4 rounded-md border border-warn bg-warn-soft px-3 py-2 text-warn">
          モデル ID または長辺上限が変わった。全画像の特徴を作り直す必要がある。学習画面から再学習する。
        </div>
      )}

      <IssueCtx.Provider value={{ errors, warns }}>
      <div className="grid gap-4 xl:grid-cols-2">
        <Card title="フォルダ">
          <Field k="paths.library_root" label="正解ルート" hint="バックエンドが動くマシン上のパス。Windows のパス（例：D:\\images\\library）をそのまま入力できる。">
            <input aria-label="正解ルート" className={`${inputCls} w-full font-mono`} value={cur.paths.library_root} onChange={(e) => update((s) => ({ ...s, paths: { ...s.paths, library_root: e.target.value } }))} />
          </Field>
          <Field k="paths.temp_dir" label="temp フォルダ" hint="分類前の画像を置く場所（アップロード先）。正解ルートの中に置いてもよい（その中の画像は学習にも保存先の候補にも使わない）。Windows のパス（例：D:\\images\\library）をそのまま入力できる。">
            <input aria-label="temp フォルダ" className={`${inputCls} w-full font-mono`} value={cur.paths.temp_dir} onChange={(e) => update((s) => ({ ...s, paths: { ...s.paths, temp_dir: e.target.value } }))} />
          </Field>
          <Field k="paths.unknown_dest" label="該当なし保存先" hint="未設定なら「該当なしフォルダへ保存」は使えない。正解ルート配下に置くと、そのフォルダは常に学習対象外になる。Windows のパス（例：D:\\images\\library）をそのまま入力できる。">
            <div className="flex gap-2">
              <input aria-label="該当なし保存先" placeholder="未設定" className={`${inputCls} w-full font-mono`} value={cur.paths.unknown_dest ?? ''} onChange={(e) => update((s) => ({ ...s, paths: { ...s.paths, unknown_dest: e.target.value === '' ? null : e.target.value } }))} />
              <Button disabled={!cur.paths.unknown_dest} onClick={() => update((s) => ({ ...s, paths: { ...s.paths, unknown_dest: null } }))}>未設定にする</Button>
            </div>
          </Field>
          <Field k="paths.data_dir" label="データフォルダ" hint="config.toml で編集する（画面からは変更しない）">
            <span className="font-mono">{cur.paths.data_dir}</span>
          </Field>
        </Card>

        <Card title="学習の対象外フォルダ">
          <Field k="training.excluded" label="対象外のフォルダ" hint="正解ルートからの相対パス。配下のフォルダも対象外になり、ハッシュも特徴量も計算しない。ライブラリ画面のチェックと同じ設定。存在しないフォルダも指定できる。">
            <ExclusionsField value={cur.training.excluded ?? []} suggestions={suggestions} onChange={(next) => update((s) => ({ ...s, training: { ...s.training, excluded: next } }))} />
          </Field>
        </Card>

        <Card title="画面">
          <Field k="ui.theme" label="配色">
            <select aria-label="配色" className={inputCls} value={cur.ui.theme ?? 'system'} onChange={(e) => update((s) => ({ ...s, ui: { ...s.ui, theme: e.target.value as 'light' | 'dark' | 'system' } }))}>
              <option value="system">OS の設定に従う</option>
              <option value="light">ライト</option>
              <option value="dark">ダーク</option>
            </select>
          </Field>
          <Field k="ui.page_size" label="一覧の表示件数" hint="受信箱を読み込む1回あたりの件数">
            <NumInput label="一覧の表示件数" value={cur.ui.page_size} min={1} step={10} onChange={(v) => update((s) => ({ ...s, ui: { ...s.ui, page_size: Math.max(1, Math.round(v)) } }))} />
          </Field>
          <Field k="upload.max_size_mb" label="アップロード上限" hint="1ファイルあたり（MB）">
            <NumInput label="アップロード上限" value={cur.upload.max_size_mb} min={1} onChange={(v) => update((s) => ({ ...s, upload: { ...s.upload, max_size_mb: Math.max(1, Math.round(v)) } }))} />
          </Field>
        </Card>

        <Card title="分類">
          <Field k="classifier.top_k" label="候補の表示件数">
            <NumInput label="候補の表示件数" value={c.top_k} min={1} max={10} onChange={(v) => update((s) => ({ ...s, classifier: { ...s.classifier, top_k: Math.min(10, Math.max(1, Math.round(v))) } }))} />
          </Field>
          <Field k="classifier.min_class_size" label="少数クラスの警告枚数" hint="これより少ないフォルダに警告を出す">
            <NumInput label="少数クラスの警告枚数" value={c.min_class_size} min={1} onChange={(v) => update((s) => ({ ...s, classifier: { ...s.classifier, min_class_size: Math.max(1, Math.round(v)) } }))} />
          </Field>
          {(['tau1', 'tau2'] as const).map((k) => (
            <Field key={k} k={`classifier.${k}`} label={k === 'tau1' ? 'しきい値 τ1' : 'しきい値 τ2'} hint={k === 'tau1' ? '最大確率がこれ未満なら該当なし' : '最大類似度がこれ未満なら該当なし'}>
              <div className="flex items-center gap-3">
                <label className="flex items-center gap-1">
                  <input type="checkbox" checked={c[k] == null} onChange={(e) => update((s) => ({ ...s, classifier: { ...s.classifier, [k]: e.target.checked ? null : 0.4 } }))} /> 自動
                </label>
                <NumInput label={`しきい値 ${k}`} value={c[k] ?? undefined} min={0} max={1} step={0.01} onChange={(v) => update((s) => ({ ...s, classifier: { ...s.classifier, [k]: Math.min(1, Math.max(0, v)) } }))} />
              </div>
            </Field>
          ))}
          <Field label="第2段分類">
            <label className="flex items-center gap-1">
              <input type="checkbox" checked={c.second_stage ?? true} onChange={(e) => update((s) => ({ ...s, classifier: { ...s.classifier, second_stage: e.target.checked } }))} /> サブフォルダまで分類する
            </label>
          </Field>
          <details className="mt-2">
            <summary className="cursor-pointer text-muted">詳細</summary>
            <Field label="タイルを学習にも使う">
              <input aria-label="タイルを学習にも使う" type="checkbox" checked={c.train_with_tiles ?? false} onChange={(e) => update((s) => ({ ...s, classifier: { ...s.classifier, train_with_tiles: e.target.checked } }))} />
            </Field>
            <Field label="全体ビューの重み">
              <NumInput label="全体ビューの重み" value={c.global_weight} min={0} max={1} step={0.05} onChange={(v) => update((s) => ({ ...s, classifier: { ...s.classifier, global_weight: v } }))} />
            </Field>
            <Field label="混在判定の確信度">
              <NumInput label="混在判定の確信度" value={c.mixed_confidence} min={0} max={1} step={0.05} onChange={(v) => update((s) => ({ ...s, classifier: { ...s.classifier, mixed_confidence: v } }))} />
            </Field>
          </details>
        </Card>

        <Card title="特徴抽出">
          <Field k="extractor.model_id" label="モデル ID" hint="変更すると全画像の特徴を作り直す必要がある（保存時に確認する）">
            <input aria-label="モデル ID" className={`${inputCls} w-full font-mono`} value={cur.extractor.model_id} onChange={(e) => update((s) => ({ ...s, extractor: { ...s.extractor, model_id: e.target.value } }))} />
          </Field>
          <Field k="extractor.model_path" label="モデルのフォルダ（任意）" hint="Hugging Face 形式のフォルダ（config.json と model.safetensors）。指定するとモデル ID より優先し、ネットワークに接続しない。相対パスは config.toml のあるフォルダ基準。Windows のパス（例：D:\\images\\library）をそのまま入力できる。">
            <input aria-label="モデルのフォルダ" aria-invalid={!!errors.byKey['extractor.model_path']} placeholder="未指定（モデル ID から取得）" className={`${inputCls} w-full font-mono`} value={cur.extractor.model_path ?? ''} onChange={(e) => update((s) => ({ ...s, extractor: { ...s.extractor, model_path: e.target.value.trim() === '' ? null : e.target.value } }))} />
          </Field>
          <Field k="extractor.long_side" label="長辺の上限（px）">
            <NumInput label="長辺の上限" value={cur.extractor.long_side} min={64} step={32} onChange={(v) => update((s) => ({ ...s, extractor: { ...s.extractor, long_side: Math.max(64, Math.round(v)) } }))} />
          </Field>
        </Card>
      </div>
      </IssueCtx.Provider>

      {confirm && (
        <ConfirmDialog title="特徴を作り直す必要がある" confirmLabel="保存する" onCancel={() => setConfirm(false)} onConfirm={() => { setConfirm(false); doSave(); }}>
          <p>モデル ID または長辺上限を変えると、キャッシュ済みの特徴が使えなくなる。保存後、全画像の特徴抽出をやり直す必要がある（学習に時間がかかる）。</p>
          <p className="text-muted">続行するか。</p>
        </ConfirmDialog>
      )}
    </div>
  );
}
