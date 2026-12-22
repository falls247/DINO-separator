import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useEffect, useMemo, useState } from 'react';
import { api, errorMessage } from '../../api/client';
import { qk, useLatestJob, useModel, useModels, useSaveSettings, useSettings, useTrainSummary } from '../../api/queries';
import { isTerminal, type Job, type ModelDetail } from '../../api/types';
import { Badge, Button, Card, ErrorNote, inputCls, PageHeader, pct, ProgressBar } from '../../components/ui';
import { CancelJobButton, isCancelled } from '../../components/CancelJobButton';
import { LastJobResult } from '../../components/LastJobResult';
import { ProgressFacts } from '../../components/ProgressFacts';
import { useJob } from '../../hooks/useJob';
import { toast, useUi } from '../../stores';
import { ConfusionMatrix } from './Confusion';
import { HeadDescription, headLabel, HeadSelect, patchLabel, useHeadProblem } from './HeadSelect';
import { HistoryPruneToggle } from './HistoryPruneToggle';
import { TileDescription, tileLabel, TileToggle } from './TileToggle';
import { holdRate } from './holdRate';
import { TargetTable } from './TargetTable';
import { ThresholdChart } from './ThresholdChart';
import { WarningSummary } from './WarningSummary';

const PHASE: Record<string, string> = { scan: '画像の確認', extract: '特徴抽出', fit: '学習', evaluate: '評価', predict: '分類' };
const PHASE_ORDER = ['scan', 'extract', 'fit', 'evaluate'];

export function TrainingPage() {
  const qc = useQueryClient();
  const summary = useTrainSummary();
  const models = useModels();
  const jobId = useUi((s) => s.jobs.train);
  const setJobId = useUi((s) => s.setJob);
  const latest = useLatestJob('train');
  const [finished, setFinished] = useState<Job | null>(null);
  const [selected, setSelected] = useState<number | null>(null);

  const { job, via } = useJob(jobId, (j) => {
    setFinished(j);
    setJobId('train', null);
    void qc.invalidateQueries({ queryKey: qk.models });
    void qc.invalidateQueries({ queryKey: qk.trainSummary });
    void qc.invalidateQueries({ queryKey: qk.inbox });
    if (j.state === 'succeeded') {
      const v = (j.result as { model_version?: number } | null)?.model_version;
      if (typeof v === 'number') setSelected(v);
      toast.success(`学習が完了した（版 ${v ?? '?'}）。受信箱の分類結果は古い扱いになる`);
    } else if (isCancelled(j)) toast.info('学習を中止した。計算済みのハッシュと特徴は次の学習で使う');
    else toast.error(`学習に失敗した：${j.error?.message ?? ''}`);
  });

  const start = useMutation({
    mutationFn: api.startTrain,
    onSuccess: (r) => {
      setFinished(null);
      setJobId('train', r.job_id);
    },
    onError: (e) => toast.error(`学習を開始できなかった：${errorMessage(e)}`),
  });

  const running = !!jobId;
  const activeVersion = models.data?.find((m) => m.active)?.version ?? null;
  const shown = selected ?? activeVersion;
  const s = summary.data;
  const headProblem = useHeadProblem(); // 選択中の学習方法を学習できない理由（あれば開始ボタンを押せない）

  return (
    <div className="h-full overflow-auto p-5">
      <PageHeader title="学習" sub="正解画像から分類器を学習する。保存・修正した画像は次回の学習に自動で含まれる。" />

      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_340px]">
        <div className="min-w-0 space-y-4">
          <Card title="学習の実行">
            {summary.error && <ErrorNote error={summary.error} onRetry={() => void summary.refetch()} />}
            {s && (
              <>
                <dl className="mb-3 grid grid-cols-4 gap-2 text-center" aria-label="学習開始前の要約">
                  <Sum label="分類対象" v={s.n_targets} />
                  <Sum label="振り分け先" v={s.n_destinations} />
                  <Sum label="画像" v={s.n_images} unit="枚" />
                  <Sum label="前回からの増分" v={s.n_new_since_last} unit="枚" />
                </dl>
                <WarningSummary warnings={s.warnings} className="mb-3" />
              </>
            )}
            <div className="flex items-center gap-3">
              <Button variant="primary" disabled={running || start.isPending || !s || !!headProblem} onClick={() => start.mutate()}>
                {running ? '学習中…' : '学習を開始'}
              </Button>
              <HeadSelect disabled={running || start.isPending} />
              <TileToggle disabled={running || start.isPending} />
              {job && !finished && !isTerminal(job) && <CancelJobButton job={job} />}
              <span className="text-xs text-muted">
                {s?.last_model_version != null ? `前回の版：${s.last_model_version}` : '未学習'}
                {s && s.n_uncached > 0 && ` / 特徴の未計算：${s.n_uncached} 枚`}
              </span>
            </div>
            <HeadDescription className="mt-2" disabled={running || start.isPending} />
            <TileDescription className="mt-1" />
            {job && !finished && <JobProgress job={job} via={via} />}
            {!running && (finished ?? latest.data) && <LastJobResult job={(finished ?? latest.data) as Job} activeVersion={models.isFetching ? undefined : (activeVersion ?? undefined)} />}
          </Card>

          {models.error && <ErrorNote error={models.error} onRetry={() => void models.refetch()} />}
          {shown != null ? <Evaluation version={shown} /> : models.data && <Card title="評価結果"><p className="text-muted">まだ学習していない。「学習を開始」で最初の版を作る。</p></Card>}
        </div>

        <div className="space-y-4">
          <History selected={shown} onSelect={setSelected} />
          {shown != null && <Thresholds version={shown} />}
        </div>
      </div>
    </div>
  );
}

function Sum({ label, v, unit }: { label: string; v: number; unit?: string }) {
  return (
    <div className="rounded-md bg-surface2 px-1 py-2">
      <dt className="text-[11px] text-muted">{label}</dt>
      <dd className="text-lg font-bold tnum">
        {v.toLocaleString()}
        {unit && <span className="ml-0.5 text-xs font-normal">{unit}</span>}
      </dd>
    </div>
  );
}

export function JobProgress({ job, via }: { job: Job; via: 'sse' | 'poll' | null }) {
  const phase = job.progress.phase ?? null;
  const idx = phase ? PHASE_ORDER.indexOf(phase) : -1;
  return (
    <div className="mt-3 space-y-2" aria-live="polite">
      {job.kind === 'train' && (
        <ol className="flex items-center gap-2 text-xs" aria-label="学習の段階">
          {PHASE_ORDER.map((p, i) => (
            <li key={p} className="flex items-center gap-2">
              <span className={`rounded px-2 py-0.5 font-semibold ${i < idx || job.state === 'succeeded' ? 'bg-ok-soft text-ok' : i === idx ? 'bg-accent text-accent-fg' : 'bg-surface2 text-muted'}`}>{PHASE[p]}</span>
              {i < PHASE_ORDER.length - 1 && <span className="text-muted">→</span>}
            </li>
          ))}
        </ol>
      )}
      {job.progress.detail?.stage === 'listing' ? (
        <p className="text-xs text-muted">{PHASE.scan}：全体の量を数えている</p>
      ) : (
        <ProgressBar done={job.progress.done} total={job.progress.total} label={`${phase ? PHASE[phase] : ''}${job.state === 'queued' ? '（待機中）' : ''}`} />
      )}
      <ProgressFacts progress={job.progress} />
      <p className="text-[11px] text-muted">進捗の取得：{via === 'sse' ? 'SSE' : via === 'poll' ? 'ポーリング（SSE が使えないため）' : '接続中'}</p>
    </div>
  );
}

function History({ selected, onSelect }: { selected: number | null; onSelect: (v: number) => void }) {
  const qc = useQueryClient();
  const models = useModels();
  const activate = useMutation({
    mutationFn: (v: number) => api.activateModel(v),
    onSuccess: (m) => {
      void qc.invalidateQueries({ queryKey: qk.models });
      void qc.invalidateQueries({ queryKey: qk.inbox });
      toast.success(`版 ${m.version} を使用する。受信箱の分類結果は古い扱いになるため、再分類する`);
    },
    onError: (e) => toast.error(`切り替えられなかった：${errorMessage(e)}`),
  });
  return (
    <Card title="学習履歴">
      <HistoryPruneToggle />
      {models.data?.length === 0 && <p className="text-muted">履歴なし</p>}
      <ul className="-my-1 divide-y divide-border">
        {models.data?.map((m) => (
          <li key={m.version} className={`flex items-center gap-2 py-2 ${selected === m.version ? '' : ''}`}>
            <button type="button" onClick={() => onSelect(m.version)} aria-pressed={selected === m.version} className={`min-w-0 flex-1 rounded px-1.5 py-0.5 text-left hover:bg-surface2 ${selected === m.version ? 'bg-accent-soft' : ''}`}>
              <div className="flex items-center gap-1.5">
                <span className="font-bold tnum">版 {m.version}</span>
                {m.active && <Badge tone="ok">使用中</Badge>}
                {!m.usable && <Badge tone="danger" title={m.unusable_reason ?? ''}>使用不可</Badge>}
              </div>
              <div className="text-[11px] text-muted tnum">
                {new Date(m.created_at).toLocaleString('ja-JP', { dateStyle: 'short', timeStyle: 'short' })}・{m.n_images.toLocaleString()} 枚・正解率 {pct(m.accuracy, 1)}
              </div>
              <div className="text-[11px] text-muted">
                学習方法：{headLabel(m.head)}
                {tileLabel(m.train_with_tiles) && `・${tileLabel(m.train_with_tiles)}`}
                {patchLabel(m.patch_grid) && `・${patchLabel(m.patch_grid)}`}
              </div>
              {!m.usable && <div className="text-[11px] text-danger">{m.unusable_reason}</div>}
            </button>
            <Button disabled={m.active || !m.usable || activate.isPending} onClick={() => activate.mutate(m.version)} className="!px-2 !py-0.5 text-xs">
              使用する
            </Button>
          </li>
        ))}
      </ul>
    </Card>
  );
}

function Evaluation({ version }: { version: number }) {
  const { data, error, isPending } = useModel(version);
  const minSize = useSettings().data?.settings.classifier.min_class_size ?? 5;
  if (error) return <ErrorNote error={error} />;
  if (isPending || !data) return <Card title="評価結果"><p className="text-muted">読み込み中…</p></Card>;
  const m = data.metrics;
  return (
    <Card title={`評価結果（版 ${data.version}）`} actions={<span className="text-xs text-muted tnum">学習方法：{headLabel(m.head)}・{tileLabel(m.train_with_tiles) && `${tileLabel(m.train_with_tiles)}・`}{m.cv_folds} 分割交差検証・{m.n_samples.toLocaleString()} 枚・{m.duration_sec.toFixed(1)} 秒</span>}>
      <p className="mb-3 rounded-md bg-warn-soft px-3 py-2 text-xs text-warn">
        似通った画像（出どころが同じものなど）が学習と検証に分かれるため、これらの数値は実際の分類の実力より高く出ることがある。
      </p>
      <dl className="mb-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
        <Big label="全体正解率" v={pct(m.accuracy, 1)} />
        <Big label="上位3件正解率" v={pct(m.top3_accuracy, 1)} />
        <Big label="分類対象" v={`${m.n_targets}`} />
        <Big label="振り分け先" v={`${m.n_destinations}`} />
      </dl>

      <h3 className="mb-1 font-bold">分類対象別の適合率・再現率</h3>
      <TargetTable metrics={m} minSize={minSize} />

      <h3 className="mb-1 font-bold">混同行列</h3>
      <ConfusionMatrix confusion={m.stage1.confusion} version={data.version} />

      <WarningSummary warnings={m.warnings} className="mt-4" />
    </Card>
  );
}

function Big({ label, v }: { label: string; v: string }) {
  return (
    <div className="rounded-md bg-surface2 px-3 py-2">
      <dt className="text-[11px] text-muted">{label}</dt>
      <dd className="text-xl font-bold tnum">{v}</dd>
    </div>
  );
}

function UnknownDetectionView({ ud }: { ud?: NonNullable<ModelDetail['metrics']['unknown_detection']> | null }) {
  if (!ud) return null;
  const rows = [...ud.per_target].sort((a, b) => a.unknown_rate - b.unknown_rate);
  return (
    <div className="mb-3 rounded-md bg-surface2 px-3 py-2">
      <div className="text-[11px] text-muted">未学習の分類対象の検出率（平均）</div>
      <div className="text-xl font-bold tnum" data-testid="unknown-mean">
        {(ud.mean_rate * 100).toFixed(1)}%
      </div>
      <p className="mb-1 text-[11px] text-muted">学習時のしきい値（自動値、または学習時の設定値）で計算した値。スライダーには追従しない。</p>
      {rows.length > 0 && (
        <ul className="m-0 max-h-40 list-none overflow-auto p-0 text-xs" aria-label="分類対象別の検出率（低い順）" tabIndex={0}>
          {rows.map((r) => (
            <li key={r.target} className="flex justify-between gap-2 py-0.5">
              <span className="truncate">{r.target}</span>
              <span className="tnum">{(r.unknown_rate * 100).toFixed(1)}%</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function Thresholds({ version }: { version: number }) {
  const model = useModel(version);
  const settings = useSettings();
  const save = useSaveSettings();
  const cls = settings.data?.settings.classifier;
  const auto = model.data?.thresholds;
  // draft: undefined = 設定値に従う、null = 自動、number = 手動
  const [d1, setD1] = useState<number | null | undefined>(undefined);
  const [d2, setD2] = useState<number | null | undefined>(undefined);
  useEffect(() => {
    setD1(undefined);
    setD2(undefined);
  }, [cls?.tau1, cls?.tau2]);

  const t1 = d1 === undefined ? (cls?.tau1 ?? null) : d1;
  const t2 = d2 === undefined ? (cls?.tau2 ?? null) : d2;
  const e1 = t1 ?? auto?.tau1 ?? 0;
  const e2 = t2 ?? auto?.tau2 ?? 0;
  const cv = (model.data as ModelDetail | undefined)?.metrics.cv_scores;
  const rate = useMemo(() => (cv ? holdRate(cv.max_prob, cv.max_sim, e1, e2) : null), [cv, e1, e2]);
  const dirty = d1 !== undefined || d2 !== undefined;

  return (
    <Card title="該当なし判定のしきい値">
      <p className="mb-3 text-xs text-muted">最大確率が τ1 未満、または学習画像との最大類似度が τ2 未満の画像を「該当なし」にして保留へ回す。</p>
      {[
        { name: 'τ1（最大確率）', v: t1, eff: e1, auto: auto?.tau1, set: setD1, scores: cv?.max_prob },
        { name: 'τ2（最大類似度）', v: t2, eff: e2, auto: auto?.tau2, set: setD2, scores: cv?.max_sim },
      ].map((r) => (
        <div key={r.name} className="mb-3">
          <div className="mb-1 flex items-center justify-between">
            <label className="font-medium" htmlFor={`tau-${r.name}`}>
              {r.name}
            </label>
            <label className="flex items-center gap-1 text-xs text-muted">
              <input type="checkbox" checked={r.v === null} onChange={(e) => r.set(e.target.checked ? null : Math.round(r.eff * 100) / 100)} />
              自動{r.auto != null && `（${r.auto.toFixed(2)}）`}
            </label>
          </div>
          {r.scores && <ThresholdChart label={r.name} values={r.scores} threshold={r.eff} auto={r.auto} />}
          <div className="flex items-center gap-2">
            <input id={`tau-${r.name}`} type="range" min={0} max={1} step={0.01} value={r.eff} disabled={r.v === null} onChange={(e) => r.set(Number(e.target.value))} className="flex-1 accent-[var(--accent)]" />
            <input type="number" aria-label={`${r.name} の値`} min={0} max={1} step={0.01} value={r.eff.toFixed(2)} disabled={r.v === null} onChange={(e) => r.set(Math.min(1, Math.max(0, Number(e.target.value))))} className={`${inputCls} w-16 tnum`} />
          </div>
        </div>
      ))}
      <div className="mb-3 rounded-md bg-surface2 px-3 py-2">
        <div className="text-[11px] text-muted">保留率の目安（版 {version} の交差検証）</div>
        <div className="text-xl font-bold tnum" data-testid="hold-rate">
          {rate == null ? '—' : `${(rate * 100).toFixed(1)}%`}
        </div>
      </div>
      <UnknownDetectionView ud={(model.data as ModelDetail | undefined)?.metrics.unknown_detection} />
      <div className="flex justify-end gap-2">
        <Button disabled={!dirty} onClick={() => { setD1(undefined); setD2(undefined); }}>
          元に戻す
        </Button>
        <Button
          variant="primary"
          disabled={!dirty || save.isPending}
          onClick={() =>
            save.mutate(
              (s) => ({ ...s, classifier: { ...s.classifier, tau1: t1, tau2: t2 } }),
              { onSuccess: () => toast.success('しきい値を保存した（config.toml）。再分類すると反映される'), onError: (e) => toast.error(`保存できなかった：${errorMessage(e)}`) },
            )
          }
        >
          保存
        </Button>
      </div>
    </Card>
  );
}
