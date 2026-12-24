/**
 * モックの状態とロジック（MSW に依存しない）。ハンドラはここを呼ぶだけの薄い層にする。
 * 状態はメモリ上。設定（除外設定を含む）だけは config.toml の代わりに localStorage へ写す。
 */
import type {
  Candidate,
  CvResultItem,
  CvResultsPage,
  InboxItem,
  ItemAction,
  ItemActionResult,
  ItemFlag,
  ItemStatus,
  Job,
  LibraryTree,
  ModelDetail,
  ModelSummary,
  Operation,
  SettingsBody,
  SettingsResponse,
  TrainHeads,
  TrainMetrics,
  TrainSummary,
  TreeNode,
  UploadResult,
} from '../api/types';
import { hashString, mulberry32 } from './rng';

export interface MockOptions {
  /** 受信箱の初期件数 */
  inbox: number;
  /** 初期の学習済みモデル数（0 で未学習） */
  models: number;
  /** false で SSE を失敗させ、ポーリングへの切り替えを確認する */
  sse: boolean;
  /** ジョブの進行速度（2 で倍速） */
  speed: number;
  /** true で、再読み込みのあいだに終わった未表示のジョブ（学習：成功と失敗画像、分類：再起動で中断）を初期状態に持つ */
  finished: boolean;
}

export function parseOptions(search: string, env: Record<string, string | undefined> = {}): MockOptions {
  const p = new URLSearchParams(search);
  const num = (k: string, envKey: string, d: number) => {
    const v = Number(p.get(k) ?? env[envKey]);
    return Number.isFinite(v) && (p.get(k) ?? env[envKey]) !== undefined && (p.get(k) ?? env[envKey]) !== '' ? v : d;
  };
  return {
    inbox: Math.max(0, Math.floor(num('mock_inbox', 'VITE_MOCK_INBOX', 48))),
    models: Math.max(0, Math.floor(num('mock_models', 'VITE_MOCK_MODELS', 3))),
    sse: (p.get('mock_sse') ?? env.VITE_MOCK_SSE ?? '1') !== '0',
    speed: Math.max(0.1, num('mock_speed', 'VITE_MOCK_SPEED', 1)),
    finished: (p.get('mock_finished') ?? env.VITE_MOCK_FINISHED ?? '0') === '1',
  };
}

export class MockHttpError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
  ) {
    super(message);
  }
}

const LIBRARY_ROOT = 'D:/dino-separator/library';
const CONFIG_KEY = 'mock:config.toml';

/** [パス, 直下の枚数] */
const FOLDERS: [string, number][] = [
  ['分類対象A', 12],
  ['分類対象A/サブX', 40],
  ['分類対象A/サブY', 35],
  ['分類対象A/サブZ', 3],
  ['分類対象B', 0],
  ['分類対象B/サブ1', 50],
  ['分類対象B/サブ2', 48],
  ['分類対象C', 60],
  ['分類対象D', 4],
  ['分類対象E', 20],
  ['分類対象E/サブP', 25],
  ['分類対象E/サブQ', 30],
];

type HeadName = NonNullable<SettingsBody['classifier']['head']>;
const HEAD_NAMES: HeadName[] = ['mlp', 'logreg', 'view_mean', 'view_attn', 'view_mvt', 'view_mvt_xy', 'patch_mean', 'patch_xattn', 'patch_xattn2', 'hierarchical', 'hierarchical_1', 'hierarchical_mean'];

const DEFAULT_SETTINGS: SettingsBody = {
  paths: { library_root: LIBRARY_ROOT, temp_dir: 'D:/dino-separator/temp', unknown_dest: null, data_dir: './data' },
  training: { excluded: [], auto_prune_history: false },
  classifier: {
    top_k: 3,
    min_class_size: 5,
    second_stage: true,
    tau1: null,
    tau2: null,
    train_with_tiles: false,
    global_weight: 0.5,
    mixed_confidence: 0.7,
    head: 'mlp',
    patch_grid: 16,
  },
  extractor: { model_id: 'facebook/dinov3-vitl16-pretrain-lvd1689m', model_path: null, long_side: 768, tile_overlap: 0.2, min_short_side: 224, batch_size: 8 },
  upload: { max_size_mb: 50 },
  ui: { theme: 'system', page_size: 200 },
};

interface MockItem extends InboxItem {
  hold_reason: 'auto' | 'user' | null;
  flags: ItemFlag[];
  candidates: Candidate[];
  stale: boolean;
  blob?: { type: string; data: ArrayBuffer };
}

interface MockModel extends ModelDetail {
  unusable_reason: string | null;
}

interface MockOp extends Operation {
  blockedReason?: string;
  snapshot: MockItem;
  dest_folder: string;
}

interface MockJob {
  id: string;
  kind: 'train' | 'classify';
  createdAt: number;
  durationMs: number;
  itemIds: string[] | null;
  total: number;
  applied: boolean;
  nImages: number;
  nUncached: number;
  /** 中止で止まる時刻（実 API と同じく、受け付けてから次の区切りで止まる） */
  cancelAt?: number;
}

const iso = (t: number) => new Date(t).toISOString();

function normalizeSettings(s: SettingsBody): SettingsBody {
  return structuredClone(s);
}

const round3 = (x: number) => Math.round(x * 1000) / 1000;

export class MockDb {
  readonly options: MockOptions;
  settings: SettingsBody;
  counts = new Map<string, number>();
  folders = new Set<string>();
  items = new Map<string, MockItem>();
  moved = new Map<string, MockItem>();
  ops: MockOp[] = [];
  models: MockModel[] = [];
  jobs = new Map<string, MockJob>();
  newSinceLast = 40;
  private seq = { item: 0, op: 0, job: 0 };

  constructor(options: MockOptions, storage?: Pick<Storage, 'getItem' | 'setItem'>) {
    this.options = options;
    this.storage = storage;
    this.settings = this.loadSettings();
    for (const [p, n] of FOLDERS) {
      this.folders.add(p);
      this.counts.set(p, n);
    }
    this.ensureUnknownFolder();
    this.seedModels();
    this.seedItems();
    if (options.finished) this.seedFinishedJobs();
  }

  /** 該当なし保存先が正解ルート配下なら、そのフォルダを木に含める（学習対象外の印つき）。 */
  private ensureUnknownFolder() {
    const rel = this.unknownRel();
    if (rel && !this.folders.has(rel)) {
      this.folders.add(rel);
      this.counts.set(rel, 0);
    }
  }

  private storage?: Pick<Storage, 'getItem' | 'setItem'>;

  /* ---------- 設定 ---------- */

  private loadSettings(): SettingsBody {
    try {
      const raw = this.storage?.getItem(CONFIG_KEY);
      if (raw) return normalizeSettings({ ...DEFAULT_SETTINGS, ...(JSON.parse(raw) as SettingsBody) });
    } catch {
      /* 壊れた保存値は無視 */
    }
    return normalizeSettings(DEFAULT_SETTINGS);
  }

  private persistSettings() {
    try {
      this.storage?.setItem(CONFIG_KEY, JSON.stringify(this.settings));
    } catch {
      /* 保存できなくても動かす */
    }
  }

  getSettings(): SettingsResponse {
    return { settings: structuredClone(this.settings), config_path: '/mock/dino-separator/config.toml', warnings: this.settingsWarnings(), requires_reextract: false };
  }

  private settingsWarnings(): string[] {
    const w: string[] = [];
    if (this.unknownRel() !== null) w.push('[paths.unknown_dest] 該当なし保存先が正解ルートの配下にあるため、そのフォルダは常に学習対象外になる');
    return w;
  }

  putSettings(body: SettingsBody): SettingsResponse {
    const bad = (m: string) => new MockHttpError(400, 'INVALID_SETTINGS', m);
    if (!body.paths.library_root.trim()) throw bad('[paths.library_root] 空にできない');
    if (!body.paths.temp_dir.trim()) throw bad('[paths.temp_dir] 空にできない');
    if (body.paths.unknown_dest && body.paths.unknown_dest === body.paths.temp_dir) throw bad('[paths.unknown_dest] temp フォルダと同じ場所は指定できない');
    const mp = body.extractor.model_path;
    if (mp && /missing|invalid/i.test(mp)) throw bad(`[extractor.model_path] フォルダが見つからない、または config.json・model.safetensors がない: ${mp}`);
    const c = body.classifier;
    if (!Number.isInteger(c.top_k ?? 3) || (c.top_k ?? 3) < 1 || (c.top_k ?? 3) > 10) throw bad('[classifier.top_k] 候補の表示件数は 1〜10');
    for (const t of [c.tau1, c.tau2]) if (t != null && (t < 0 || t > 1)) throw bad('[classifier.tau1] しきい値は 0〜1');
    if ((c.min_class_size ?? 5) < 1) throw bad('[classifier.min_class_size] 少数クラスの警告枚数は 1 以上');
    if ((body.ui.page_size ?? 200) < 1) throw bad('[ui.page_size] 一覧の表示件数は 1 以上');
    const reextract =
      body.extractor.model_id !== this.settings.extractor.model_id || (body.extractor.model_path ?? null) !== (this.settings.extractor.model_path ?? null) || (body.extractor.long_side ?? 768) !== (this.settings.extractor.long_side ?? 768);
    for (const p of body.training.excluded ?? []) {
      const parts = p.replace(/\\/g, '/').split('/').filter(Boolean);
      if (parts.includes('..')) throw bad(`[training.excluded] invalid relative path: '${p}'`);
      if (parts.some((x) => x.startsWith('.'))) throw bad(`[training.excluded] hidden folder cannot be excluded: '${p}'`);
    }
    const next = normalizeSettings(body);
    next.training.excluded = this.normalizeExclusions(next.training.excluded ?? []);
    this.settings = next;
    this.ensureUnknownFolder();
    this.persistSettings();
    return { settings: structuredClone(next), config_path: '/mock/dino-separator/config.toml', warnings: this.settingsWarnings(), requires_reextract: reextract };
  }

  /** 正解ルート配下の該当なし保存先（相対パス）。外なら null。 */
  private unknownRel(): string | null {
    const u = this.settings.paths.unknown_dest;
    const root = this.settings.paths.library_root.replace(/\/+$/, '');
    if (!u) return null;
    const norm = u.replace(/\\/g, '/').replace(/\/+$/, '');
    if (norm.startsWith(root + '/')) return norm.slice(root.length + 1);
    return null;
  }

  /* ---------- ライブラリ ---------- */

  private normalizeExclusions(paths: string[]): string[] {
    // 実 API と同じく、存在しないフォルダも受け付ける
    const set = [...new Set(paths.map((p) => p.trim().replace(/\\/g, '/').replace(/^\/+|\/+$/g, '')))].filter(Boolean).sort();
    return set.filter((p) => !set.some((q) => q !== p && p.startsWith(q + '/')));
  }

  putExclusions(excluded: string[]): { excluded: string[] } {
    const normalized = this.normalizeExclusions(excluded);
    this.settings.training.excluded = normalized;
    this.persistSettings();
    return { excluded: normalized };
  }

  createFolder(parent: string, name: string): { path: string; created: boolean } {
    if (!name.trim() || /[\\/:*?"<>|]/.test(name) || name === '.' || name === '..') throw new MockHttpError(400, 'INVALID_NAME', 'フォルダ名に使えない文字が含まれる');
    if (parent && !this.folders.has(parent)) throw new MockHttpError(404, 'NOT_FOUND', '親フォルダが存在しない');
    const path = parent ? `${parent}/${name}` : name;
    const created = !this.folders.has(path);
    if (created) {
      this.folders.add(path);
      this.counts.set(path, 0);
    }
    return { path, created };
  }

  isExcluded(path: string): boolean {
    const ex = this.settings.training.excluded ?? [];
    return ex.some((e) => path === e || path.startsWith(e + '/'));
  }

  private isTrainable(path: string): boolean {
    return !this.isExcluded(path) && path !== this.unknownRel() && !path.startsWith((this.unknownRel() ?? '\0') + '/');
  }

  private warningsFor(path: string): NonNullable<TreeNode['warnings']> {
    const n = this.counts.get(path) ?? 0;
    const min = this.settings.classifier.min_class_size ?? 5;
    if (n === 1) return ['SINGLE_IMAGE_EXCLUDED'];
    if (n > 0 && n < min) return ['FEW_IMAGES'];
    return [];
  }

  getTree(): LibraryTree {
    const all = [...this.folders].sort((a, b) => a.localeCompare(b, 'ja'));
    const unknown = this.unknownRel();
    const total = (p: string) => all.filter((q) => q === p || q.startsWith(p + '/')).reduce((s, q) => s + (this.counts.get(q) ?? 0), 0);
    const build = (path: string): TreeNode => {
      const prefix = path ? path + '/' : '';
      const kids = all.filter((q) => q.startsWith(prefix) && q !== path && !q.slice(prefix.length).includes('/'));
      const explicit = (this.settings.training.excluded ?? []).includes(path);
      const byParent = !!path && this.isExcluded(path) && !explicit;
      return {
        path,
        name: path.split('/').pop() ?? '',
        direct_count: this.counts.get(path) ?? 0,
        total_count: total(path),
        excluded: explicit,
        excluded_by_parent: byParent,
        is_unknown_dest: path !== '' && path === unknown,
        warnings: path ? this.warningsFor(path) : [],
        children: kids.map(build),
      };
    };
    const root = build('');
    return {
      root,
      summary: this.librarySummary(),
      unreadable: [
        { path: '分類対象C/broken_001.png', reason: '画像として読み込めない（途中で切れている）' },
        { path: '分類対象E/サブP/scan.tiff', reason: '未対応の形式' },
      ],
    };
  }

  private librarySummary() {
    const trainable = [...this.folders].filter((p) => this.isTrainable(p) && (this.counts.get(p) ?? 0) > 0);
    const targets = new Set(trainable.map((p) => p.split('/')[0]));
    return {
      n_targets: targets.size,
      n_destinations: trainable.length,
      n_images: trainable.reduce((s, p) => s + (this.counts.get(p) ?? 0), 0),
      n_unhashed: 0,
    };
  }

  /* ---------- 学習・モデル ---------- */

  private seedModels() {
    const n = this.options.models;
    for (let v = 1; v <= n; v++) {
      const m = this.makeModel(v, v === n, 1100 + v * 120, iso(Date.now() - (n - v + 1) * 86400000 * 2));
      if (v === 1 && n >= 3) {
        m.usable = false;
        m.unusable_reason = '旧しきい値の形式で保存されたため、そのままでは使えない';
      }
      this.models.push(m);
    }
  }

  private makeModel(version: number, active: boolean, nImages: number, createdAt: string): MockModel {
    const metrics = this.makeMetrics(version, nImages);
    return {
      version,
      created_at: createdAt,
      n_images: nImages,
      accuracy: metrics.accuracy,
      top3_accuracy: metrics.top3_accuracy,
      head: metrics.head ?? null,
      train_with_tiles: metrics.train_with_tiles ?? null,
      patch_grid: metrics.patch_grid ?? null,
      active,
      usable: true,
      unusable_reason: null,
      model_id: this.settings.extractor.model_id,
      metrics,
      thresholds: { tau1: 0.35, tau2: 0.4 },
    };
  }

  private makeMetrics(seed: number, nImages: number): TrainMetrics {
    const rnd = mulberry32(seed * 7919);
    const head = this.settings.classifier.head ?? 'mlp';
    const trainable = [...this.folders].filter((p) => this.isTrainable(p) && (this.counts.get(p) ?? 0) > 0);
    const targets = [...new Set(trainable.map((p) => p.split('/')[0] as string))];
    const support = (t: string) => trainable.filter((p) => p === t || p.startsWith(t + '/')).reduce((s, p) => s + (this.counts.get(p) ?? 0), 0);
    const per_target = targets.map((t) => ({ target: t, precision: 0.84 + rnd() * 0.15, recall: 0.82 + rnd() * 0.17, support: support(t) }));
    const matrix = per_target.map((pt, i) => {
      const row = targets.map(() => 0);
      const hit = Math.round(pt.support * pt.recall);
      row[i] = hit;
      let rest = pt.support - hit;
      while (rest > 0) {
        const j = Math.floor(rnd() * targets.length);
        if (j !== i || targets.length === 1) {
          row[j] = (row[j] ?? 0) + 1;
          rest--;
        }
        if (targets.length === 1) break;
      }
      return row;
    });
    const stage2 = targets.map((t) => {
      const subs = trainable.filter((p) => p.startsWith(t + '/'));
      const min = this.settings.classifier.min_class_size ?? 5;
      const method = (subs.length < 2 ? 'none' : head === 'mlp' ? 'mlp' : subs.some((p) => (this.counts.get(p) ?? 0) < min) ? 'knn' : 'logreg') as 'logreg' | 'knn' | 'none' | 'mlp';
      return { target: t, method, n_classes: subs.length, accuracy: subs.length >= 2 ? 0.8 + rnd() * 0.17 : null };
    });
    const maxProb: number[] = [];
    const maxSim: number[] = [];
    for (let i = 0; i < 2000; i++) {
      maxProb.push(rnd() < 0.9 ? 0.55 + rnd() * 0.45 : 0.1 + rnd() * 0.45);
      maxSim.push(rnd() < 0.92 ? 0.5 + rnd() * 0.5 : 0.15 + rnd() * 0.35);
    }
    const round = (x: number) => Math.round(x * 1000) / 1000;
    return {
      head,
      train_with_tiles: this.settings.classifier.train_with_tiles ?? false,
      patch_grid: head.startsWith('patch_') || head.startsWith('hierarchical') ? (this.settings.classifier.patch_grid ?? 16) : null,
      n_samples: nImages,
      n_targets: targets.length,
      n_destinations: trainable.length,
      cv_folds: 5,
      duration_sec: 8 + rnd() * 10,
      accuracy: round(0.88 + rnd() * 0.09),
      top3_accuracy: round(0.97 + rnd() * 0.03),
      stage1: { per_target: per_target.map((p) => ({ ...p, precision: round(p.precision), recall: round(p.recall) })), confusion: { labels: targets, matrix } },
      stage2,
      class_counts: trainable.map((p) => ({ path: p, target: p.split('/')[0] as string, count: this.counts.get(p) ?? 0 })),
      warnings: trainable.filter((p) => this.warningsFor(p).length).map((p) => ({ code: this.warningsFor(p)[0] ?? 'FEW_IMAGES', path: p, message: `${p} は画像が少ない` })),
      unknown_detection: {
        per_target: targets.map((t) => ({ target: t, unknown_rate: round(0.6 + rnd() * 0.35) })),
        mean_rate: 0.78,
      },
      cv_scores: { max_prob: maxProb.map(round), max_sim: maxSim.map(round) },
    };
  }

  listModels(): ModelSummary[] {
    return [...this.models]
      .sort((a, b) => b.version - a.version)
      .map(({ metrics: _m, thresholds: _t, ...rest }) => rest);
  }

  getModel(version: number): ModelDetail {
    const m = this.models.find((x) => x.version === version);
    if (!m) throw new MockHttpError(404, 'NOT_FOUND', `版 ${version} は存在しない`);
    return structuredClone(m);
  }

  /** 混同行列の件数どおりに画像ごとの結果を作る。最古の版（複数あるとき）は「結果なし」の古い版として振る舞う。 */
  cvResults(version: number, truth: string | null, predicted: string | null, page: number, pageSize: number): CvResultsPage {
    const m = this.getModel(version);
    if (version === 1 && this.models.length > 1) return { version, available: false, total: 0, page, page_size: pageSize, items: [] };
    const { labels, matrix } = m.metrics.stage1.confusion;
    const rows: CvResultItem[] = [];
    matrix.forEach((row, i) =>
      row.forEach((n, j) => {
        const t = labels[i] as string;
        const p = labels[j] as string;
        if ((truth && t !== truth) || (predicted && p !== predicted)) return;
        const rnd = mulberry32(hashString(`cv${version}-${i}-${j}`));
        for (let k = 0; k < n; k++) {
          const prob = i === j ? 0.3 + rnd() * 0.7 : 0.4 + rnd() * 0.6;
          rows.push({
            sha256: `cv${version}x${i}x${j}x${k}`.padEnd(64, '0'),
            path: `${t}/img_${String(k + 1).padStart(3, '0')}.jpg`,
            truth_target: t,
            truth_dest: t,
            predicted_target: p,
            candidates: [
              { path: p, target: p, score: round3(prob) },
              { path: t, target: t, score: round3((1 - prob) * 0.6) },
              { path: labels[(i + 1) % labels.length] as string, target: labels[(i + 1) % labels.length] as string, score: round3((1 - prob) * 0.2) },
            ],
            max_prob: round3(prob),
            max_sim: round3(0.5 + rnd() * 0.5),
          });
        }
      }),
    );
    const diag = truth !== null && truth === predicted;
    rows.sort((a, b) => (diag ? a.max_prob - b.max_prob : b.max_prob - a.max_prob) || a.path.localeCompare(b.path));
    return { version, available: true, total: rows.length, page, page_size: pageSize, items: rows.slice((page - 1) * pageSize, page * pageSize) };
  }

  activateModel(version: number): ModelSummary {
    const m = this.models.find((x) => x.version === version);
    if (!m) throw new MockHttpError(404, 'NOT_FOUND', `版 ${version} は存在しない`);
    if (!m.usable) throw new MockHttpError(409, 'MODEL_NOT_READY', m.unusable_reason ?? 'この版は使えない');
    if (!m.active) {
      for (const x of this.models) x.active = x.version === version;
      this.invalidatePredictions();
    }
    return this.listModels().find((x) => x.version === version) as ModelSummary;
  }

  trainSummary(): TrainSummary {
    const s = this.librarySummary();
    const warnings = [...this.folders]
      .filter((p) => this.isTrainable(p) && this.warningsFor(p).length)
      .map((p) => ({ code: this.warningsFor(p)[0] ?? 'FEW_IMAGES', path: p, message: `${p} は画像が少ない（${this.counts.get(p)} 枚）` }));
    return {
      ...s,
      n_new_since_last: this.newSinceLast,
      n_uncached: this.newSinceLast,
      last_model_version: this.models.length ? Math.max(...this.models.map((m) => m.version)) : null,
      warnings,
    };
  }

  /** 学習・分類の完了時、または版の切り替え時：分類結果を古い扱いにして未分類へ戻す（T0a 5節）。 */
  private invalidatePredictions() {
    for (const it of this.items.values()) {
      if (it.status === 'predicted' || (it.status === 'held' && it.hold_reason === 'auto')) {
        it.status = 'unclassified';
        it.hold_reason = null;
        if (it.candidates.length) it.stale = true;
      } else if (it.candidates.length) {
        it.stale = true;
      }
    }
  }

  /* ---------- ジョブ ---------- */

  /** 学習方法ごとの、学習を始められるか（実 API の train_problem と同じ規則。torch・GPU はある扱い）。 */
  trainHeads(): TrainHeads {
    const c = this.settings.classifier;
    const heads = HEAD_NAMES.map((head) => {
      const reason = head.startsWith('patch_') && c.train_with_tiles
        ? '画像の細部（パッチ）で判定する方法は全体画像だけを使う。「タイルも学習に使う」を外す'
        : (head.startsWith('view_') || head.startsWith('hierarchical')) && !c.train_with_tiles
          ? '全体とタイルをまとめて判定する方法はタイルが必要。「タイルも学習に使う」をオンにする'
          : null;
      return { head, available: reason == null, reason };
    });
    return { heads, torch_available: true, gpu_available: true, patch_channels: 1024, free_bytes: 200 * 1024 ** 3 };
  }

  startTrain(): string {
    const running = [...this.jobs.values()].find((j) => j.kind === 'train' && !j.applied && j.cancelAt == null && Date.now() < j.createdAt + j.durationMs);
    if (running) return running.id;
    const problem = this.trainHeads().heads.find((h) => h.head === (this.settings.classifier.head ?? 'mlp'));
    if (problem && !problem.available) throw new MockHttpError(400, 'INVALID_SETTINGS', problem.reason ?? '学習を始められない');
    const s = this.librarySummary();
    if (s.n_targets < 2) throw new MockHttpError(422, 'NOT_ENOUGH_DATA', '学習対象の分類対象が2つ未満');
    return this.addJob('train', null, 6000, s.n_images, Math.max(this.newSinceLast, 1));
  }

  startClassify(itemIds: string[] | null): string {
    const running = [...this.jobs.values()].find((j) => j.kind === 'classify' && !j.applied && j.cancelAt == null && Date.now() < j.createdAt + j.durationMs);
    if (running) return running.id;
    if (!this.models.some((m) => m.active)) throw new MockHttpError(409, 'MODEL_NOT_READY', '分類器が未学習。先に学習を実行');
    const ids = itemIds ?? [...this.items.values()].filter((i) => i.status === 'unclassified').map((i) => i.id);
    const target = itemIds ? ids.filter((id) => this.items.has(id)) : ids;
    return this.addJob('classify', itemIds ? target : null, 3500 + Math.min(target.length, 3000) * 2, target.length, 0);
  }

  private addJob(kind: 'train' | 'classify', itemIds: string[] | null, ms: number, total: number, nUncached: number): string {
    const id = `job_${String(++this.seq.job).padStart(4, '0')}`;
    const job: MockJob = { id, kind, createdAt: Date.now(), durationMs: ms / this.options.speed, itemIds, total, applied: false, nImages: total, nUncached };
    this.jobs.set(id, job);
    setTimeout(() => this.view(job), job.durationMs + 30);
    return id;
  }

  activeJobs(): Job[] {
    return [...this.jobs.values()].map((j) => this.view(j)).filter((j) => j.state === 'queued' || j.state === 'running');
  }

  /** 再読み込みのあいだに終わったジョブ（サーバー側に残っている想定）。 */
  private past: Job[] = [];
  private seenIds = new Set<string>();

  private seedFinishedJobs() {
    const at = Date.now() - 20 * 60_000;
    const base = { cancel_requested: false, started_at: iso(at - 600_000), created_at: iso(at - 600_000), finished_at: iso(at) };
    const done = { done: 1, total: 1 };
    // 実 API と同じく、終わった学習の版は一覧にあり使用中になっている
    const version = Math.max(0, ...this.models.map((m) => m.version)) + 1;
    for (const m of this.models) m.active = false;
    this.models.push(this.makeModel(version, true, 1200, iso(at)));
    this.past.push(
      { ...base, id: 'job_past_train', kind: 'train', state: 'succeeded', progress: { ...done, phase: 'evaluate' }, error: null, seen: false, result: { model_version: version, n_images: 1200, n_failed: 2, failures: [{ path: '分類対象C/broken_001.png', reason: '画像として読み込めない' }, { path: '分類対象A/broken_002.png', reason: '画像として読み込めない' }] } },
      { ...base, id: 'job_past_classify', kind: 'classify', state: 'failed', progress: { ...done, phase: 'predict' }, error: { code: 'JOB_FAILED', message: 'interrupted by server restart' }, seen: false, result: null },
    );
  }

  latestJob(kind: string): Job | null {
    const all = [...this.past, ...[...this.jobs.values()].map((j) => this.view(j))].filter((j) => j.kind === kind && (j.state === 'succeeded' || j.state === 'failed'));
    all.sort((a, b) => String(a.finished_at).localeCompare(String(b.finished_at)));
    const j = all.at(-1);
    return j ? { ...j, seen: this.seenIds.has(j.id) } : null;
  }

  markJobSeen(id: string): Job {
    const j = this.getJob(id);
    if (j.state === 'succeeded' || j.state === 'failed') this.seenIds.add(id);
    return { ...j, seen: this.seenIds.has(id) };
  }

  getJob(id: string): Job {
    const past = this.past.find((x) => x.id === id);
    if (past) return { ...past, seen: this.seenIds.has(id) };
    const j = this.jobs.get(id);
    if (!j) throw new MockHttpError(404, 'NOT_FOUND', `ジョブ ${id} は存在しない`);
    return this.view(j);
  }

  cancelJob(id: string): Job {
    const j = this.jobs.get(id);
    if (!j) throw new MockHttpError(404, 'NOT_FOUND', `ジョブ ${id} は存在しない`);
    if (j.cancelAt == null && Date.now() < j.createdAt + j.durationMs) j.cancelAt = Date.now() + 400;
    return this.view(j);
  }

  private view(j: MockJob): Job {
    const now = Date.now();
    const cancelled = j.cancelAt != null && now >= j.cancelAt;
    const elapsed = Math.min(now, j.cancelAt ?? now) - j.createdAt;
    const f = Math.min(1, elapsed / j.durationMs);
    const done = f >= 1 && !cancelled;
    if (done && !j.applied) this.finalize(j);
    let progress: Job['progress'];
    if (j.kind === 'classify') {
      progress = { done: done ? j.total : Math.floor(f * j.total), total: j.total, phase: 'predict' };
    } else if (f < 0.05) {
      progress = { done: Math.floor((f / 0.05) * j.nImages), total: 0, phase: 'scan', detail: { stage: 'listing', computed: 0, cached: 0, failed: 0, bytes_done: 0, bytes_total: 0 } };
    } else if (f < 0.2) {
      // 実 API と同じ形：ハッシュが必要な画像だけを total に数え、計算済みは cached に出す
      const t = Math.max(j.nUncached, 1);
      const g = (f - 0.05) / 0.15;
      const n = Math.floor(g * t);
      progress = { done: n, total: t, phase: 'scan', detail: { stage: 'hashing', todo: t, computed: n, cached: Math.max(0, j.nImages - t), failed: 0, bytes_done: n * 2_400_000, bytes_total: t * 2_400_000, rate: 18e6, rate_unit: 'bytes', eta_s: ((t - n) * 2_400_000) / 18e6 } };
    } else if (f < 0.55) {
      const t = Math.max(j.nUncached, 1);
      const n = Math.floor(((f - 0.2) / 0.35) * t);
      const cached = Math.max(0, j.nImages - t);
      progress = { done: cached + n, total: j.nImages, phase: 'extract', detail: { todo: t, computed: n, cached, failed: 0, bytes_done: 0, bytes_total: 0, rate: 4.2, rate_unit: 'items', eta_s: (t - n) / 4.2 } };
    } else if (f < 0.7) {
      progress = { done: 0, total: 1, phase: 'fit' };
    } else {
      progress = { done: done ? 5 : Math.floor(((f - 0.7) / 0.3) * 5), total: 5, phase: 'evaluate' };
    }
    return {
      id: j.id,
      kind: j.kind,
      state: cancelled ? 'failed' : done ? 'succeeded' : elapsed < 150 ? 'queued' : 'running',
      progress,
      cancel_requested: j.cancelAt != null && !cancelled,
      error: cancelled ? { code: 'JOB_CANCELLED', message: 'cancelled by user' } : null,
      result: done ? this.resultOf(j) : null,
      seen: this.seenIds.has(j.id),
      created_at: iso(j.createdAt),
      started_at: iso(j.createdAt + 100),
      finished_at: done ? iso(j.createdAt + j.durationMs) : cancelled ? iso(j.cancelAt ?? now) : null,
    };
  }

  private results = new Map<string, Record<string, unknown>>();
  private resultOf(j: MockJob) {
    return this.results.get(j.id) ?? null;
  }

  private finalize(j: MockJob) {
    j.applied = true;
    if (j.kind === 'train') {
      const version = Math.max(0, ...this.models.map((m) => m.version)) + 1;
      for (const m of this.models) m.active = false;
      this.models.push(this.makeModel(version, true, j.nImages, iso(Date.now())));
      this.newSinceLast = 0;
      this.invalidatePredictions();
      this.results.set(j.id, { model_version: version, n_images: j.nImages, n_failed: 2, failures: [{ path: '分類対象C/broken_001.png', reason: '画像として読み込めない' }] });
    } else {
      const active = this.models.find((m) => m.active);
      let n = 0;
      const ids = j.itemIds ?? [...this.items.values()].filter((i) => i.status === 'unclassified').map((i) => i.id);
      for (const id of ids) {
        const it = this.items.get(id);
        if (!it) continue;
        this.predict(it, active?.version ?? 0);
        n++;
      }
      this.results.set(j.id, { n_classified: n, n_failed: 0, failures: [] });
    }
  }

  /* ---------- 受信箱 ---------- */

  private destinations(): string[] {
    const d = [...this.folders].filter((p) => this.isTrainable(p) && (this.counts.get(p) ?? 0) > 0);
    return d.length ? d : [...this.folders].filter((p) => p !== this.unknownRel());
  }

  /** 決定的な分類結果を付ける。held(user) の項目は状態を変えない。 */
  private predict(it: MockItem, modelVersion: number) {
    const rnd = mulberry32(hashString(it.id) ^ (modelVersion * 2654435761));
    const dests = this.destinations();
    const k = this.settings.classifier.top_k ?? 3;
    const roll = rnd();
    const flags: ItemFlag[] = roll < 0.07 ? ['unknown'] : roll < 0.12 ? ['mixed'] : [];
    const pick = () => dests[Math.floor(rnd() * dests.length)] as string;
    const first = pick();
    let top = flags.includes('unknown') ? 0.18 + rnd() * 0.25 : flags.includes('mixed') ? 0.4 + rnd() * 0.1 : 0.45 + Math.pow(rnd(), 0.5) * 0.54;
    top = Math.round(top * 1000) / 1000;
    const paths = [first];
    while (paths.length < Math.min(k, dests.length)) {
      const c = pick();
      const wantOther = flags.includes('mixed') && paths.length === 1;
      if (paths.includes(c)) continue;
      if (wantOther && c.split('/')[0] === first.split('/')[0] && dests.some((d) => d.split('/')[0] !== first.split('/')[0])) continue;
      paths.push(c);
    }
    let rest = flags.includes('mixed') ? top - 0.05 : (1 - top) * (0.55 + rnd() * 0.3);
    const cands: Candidate[] = paths.map((p, i) => {
      const score = i === 0 ? top : Math.round(rest * (i === 1 ? 1 : 0.4) * 1000) / 1000;
      if (i === 1) rest = rest * 0.5;
      // 内訳は score = score1 × score2 になるように作る（第2段なしは score2 = null）
      const tgt = p.split('/')[0] as string;
      const hasSub = p.includes('/');
      const score1 = hasSub ? Math.min(1, Math.round(Math.sqrt(score) * 1000) / 1000) : score;
      const score2 = hasSub ? Math.round((score / Math.max(score1, 0.001)) * 1000) / 1000 : null;
      return { path: p, target: tgt, score, score1, score2, stage2_method: hasSub ? (i % 2 ? 'logreg' : 'knn') : 'none' };
    });
    cands.sort((a, b) => b.score - a.score);
    it.candidates = cands;
    const unknown = flags.includes('unknown');
    it.detail = {
      max_prob: unknown ? Math.round(top * 1000) / 1000 : Math.min(0.99, Math.round((top + 0.1) * 1000) / 1000),
      max_sim: unknown ? 0.31 : 0.84,
      tau1: 0.5,
      tau2: 0.45,
      tile_targets: flags.includes('mixed') ? paths.slice(0, 2).map((p, i) => ({ target: p.split('/')[0] as string, prob: 0.9 - i * 0.1 })) : [],
      neighbors: cands.slice(0, 5).concat(cands).slice(0, 5).map((c, i) => ({ sha256: `${hashString(it.id + i).toString(16).padStart(8, '0')}`.repeat(8), dest: c.path, similarity: Math.round((0.9 - i * 0.05) * 1000) / 1000 })),
    };
    it.flags = flags;
    it.model_version = modelVersion;
    it.stale = false;
    if (it.status === 'held' && it.hold_reason === 'user') return;
    if (flags.length) {
      it.status = 'held';
      it.hold_reason = 'auto';
    } else {
      it.status = 'predicted';
      it.hold_reason = null;
    }
  }

  private newItem(filename: string, width: number, height: number, sizeBytes: number, addedAt: number): MockItem {
    const id = `itm_${String(++this.seq.item).padStart(4, '0')}`;
    return {
      id,
      filename,
      width,
      height,
      size_bytes: sizeBytes,
      sha256: `mock${id}`.padEnd(64, '0'),
      status: 'unclassified',
      hold_reason: null,
      flags: [],
      candidates: [],
      model_version: null,
      stale: false,
      added_at: iso(addedAt),
    };
  }

  private seedItems() {
    const n = this.options.inbox;
    const rnd = mulberry32(12345);
    const dims: [number, number][] = [
      [800, 1200],
      [1200, 800],
      [1000, 1000],
      [700, 1300],
      [1500, 700],
    ];
    const active = this.models.find((m) => m.active)?.version ?? 0;
    const hasModel = this.options.models > 0;
    const total = n + 3;
    for (let i = 0; i < total; i++) {
      const [w, h] = dims[Math.floor(rnd() * dims.length)] as [number, number];
      const locked = i > 0 && i % 97 === 0;
      const name = `img_${String(i + 1).padStart(4, '0')}${locked ? '_locked' : ''}.${i % 5 === 0 ? 'jpg' : 'png'}`;
      const it = this.newItem(name, w, h, 80000 + Math.floor(rnd() * 900000), Date.now() - (total - i) * 60000);
      this.items.set(it.id, it);
      const r = rnd();
      if (!hasModel || r < 0.16) continue; // 未分類
      this.predict(it, active);
      if (r > 0.9 && it.status === 'predicted') {
        it.status = 'held';
        it.hold_reason = 'user';
      }
    }
    // 履歴の初期データ（先頭の3件を過去に保存したことにする）
    const first = [...this.items.values()].slice(0, 3);
    first.forEach((it, i) => {
      if (!it.candidates.length) this.predict(it, active);
      const dest = this.destinations()[i] as string;
      const res = this.moveItem(it, 'save', dest);
      const op = this.ops.find((o) => o.id === res.opId);
      if (op) {
        op.created_at = iso(Date.now() - (i + 1) * 3600_000);
        if (i === 2) op.blockedReason = '取り消し先に同名のファイルがあり、元に戻せない';
      }
    });
    this.newSinceLast = Math.max(this.newSinceLast, 40);
  }

  inboxCounts() {
    const c = { unclassified: 0, predicted: 0, held: 0 };
    for (const it of this.items.values()) c[it.status]++;
    return c;
  }

  list(q: URLSearchParams) {
    const status = q.get('status') as ItemStatus | null;
    const flag = q.get('flag');
    const target = q.get('target');
    const minS = q.get('min_score') !== null ? Number(q.get('min_score')) : null;
    const maxS = q.get('max_score') !== null ? Number(q.get('max_score')) : null;
    const sort = q.get('sort') ?? 'score_desc';
    const page = Math.max(1, Number(q.get('page') ?? 1));
    const pageSize = Math.max(1, Number(q.get('page_size') ?? this.settings.ui.page_size ?? 200));
    const top = (it: MockItem) => it.candidates[0]?.score ?? -1;
    let list = [...this.items.values()].filter((it) => {
      if (status && it.status !== status) return false;
      if (flag && !it.flags.includes(flag as ItemFlag)) return false;
      if (target && it.candidates[0]?.target !== target) return false;
      if (minS !== null && top(it) < minS) return false;
      if (maxS !== null && top(it) > maxS) return false;
      return true;
    });
    const byName = (a: MockItem, b: MockItem) => a.filename.localeCompare(b.filename, 'ja', { numeric: true });
    const cmp: Record<string, (a: MockItem, b: MockItem) => number> = {
      score_desc: (a, b) => top(b) - top(a) || byName(a, b),
      score_asc: (a, b) => top(a) - top(b) || byName(a, b),
      filename_asc: byName,
      filename_desc: (a, b) => byName(b, a),
    };
    list = list.sort(cmp[sort] ?? cmp.score_desc!);
    return {
      items: list.slice((page - 1) * pageSize, page * pageSize).map(({ blob: _b, ...rest }) => structuredClone(rest)),
      total: list.length,
      page,
      page_size: pageSize,
      counts: this.inboxCounts(),
    };
  }

  async upload(files: { name: string; type: string; size: number; blob: Blob }[]): Promise<{ results: UploadResult[] }> {
    const results: UploadResult[] = [];
    const maxBytes = (this.settings.upload.max_size_mb ?? 50) * 1024 * 1024;
    for (const f of files) {
      if (!f.type.startsWith('image/')) {
        results.push({ filename: f.name, ok: false, code: 'INVALID_IMAGE', message: '画像として読み込めない形式' });
        continue;
      }
      if (f.size > maxBytes) {
        results.push({ filename: f.name, ok: false, code: 'FILE_TOO_LARGE', message: `上限（${this.settings.upload.max_size_mb} MB）を超えている` });
        continue;
      }
      let w = 1000;
      let h = 1000;
      try {
        const bmp = await createImageBitmap(f.blob);
        w = bmp.width;
        h = bmp.height;
        bmp.close();
      } catch {
        /* SVG など。寸法は既定値 */
      }
      const stored = this.uniqueName(f.name);
      const it = this.newItem(stored, w, h, f.size, Date.now());
      it.blob = { type: f.type, data: await f.blob.arrayBuffer() };
      this.items.set(it.id, it);
      this.newSinceLast++;
      results.push({ filename: f.name, ok: true, item_id: it.id, stored_filename: stored });
    }
    return { results };
  }

  private uniqueName(name: string): string {
    const used = new Set([...this.items.values()].map((i) => i.filename));
    if (!used.has(name)) return name;
    const dot = name.lastIndexOf('.');
    const [stem, ext] = dot > 0 ? [name.slice(0, dot), name.slice(dot)] : [name, ''];
    for (let n = 1; ; n++) {
      const c = `${stem} (${n})${ext}`;
      if (!used.has(c)) return c;
    }
  }

  rescan() {
    const rnd = mulberry32(this.seq.item + 99);
    const added = 3;
    for (let i = 0; i < added; i++) {
      const it = this.newItem(`temp_${String(this.seq.item + 1).padStart(4, '0')}.png`, rnd() < 0.5 ? 900 : 1300, rnd() < 0.5 ? 1300 : 900, 200000, Date.now());
      this.items.set(it.id, it);
    }
    return { added, removed: 0, total: this.items.size };
  }

  /** 画像の配信用。移動済みの項目も返す（履歴・取り消し後の表示用）。 */
  findImage(id: string): MockItem | undefined {
    return this.items.get(id) ?? this.moved.get(id);
  }

  /* ---------- 選別・履歴 ---------- */

  private moveItem(it: MockItem, type: 'save' | 'save_unknown', destFolder: string): { opId: string } {
    const snapshot = structuredClone({ ...it, blob: undefined }) as MockItem;
    snapshot.blob = it.blob;
    this.items.delete(it.id);
    this.moved.set(it.id, it);
    const op: MockOp = {
      id: `op_${String(++this.seq.op).padStart(4, '0')}`,
      created_at: iso(Date.now()),
      type,
      item_id: it.id,
      filename: it.filename,
      src_filename: it.filename,
      dest_area: type === 'save' ? 'library' : 'unknown',
      dest_path: type === 'save' ? `${destFolder}/${it.filename}` : it.filename,
      undone: false,
      undone_at: null,
      snapshot,
      dest_folder: destFolder,
    };
    this.ops.unshift(op);
    if (type === 'save') {
      this.counts.set(destFolder, (this.counts.get(destFolder) ?? 0) + 1);
      this.newSinceLast++;
    }
    return { opId: op.id };
  }

  runActions(actions: ItemAction[]): { results: ItemActionResult[] } {
    const results = actions.map((a): ItemActionResult => {
      const fail = (code: NonNullable<ItemActionResult['code']>, message: string): ItemActionResult => ({ item_id: a.item_id, ok: false, code, message });
      const it = this.items.get(a.item_id);
      if (!it) return fail('NOT_FOUND', '受信箱に存在しない（すでに移動済みの可能性）');
      switch (a.type) {
        case 'hold':
          it.status = 'held';
          it.hold_reason = 'user';
          return { item_id: a.item_id, ok: true };
        case 'unhold':
          it.status = it.candidates.length && !it.stale ? 'predicted' : 'unclassified';
          it.hold_reason = null;
          return { item_id: a.item_id, ok: true };
        case 'save': {
          if (!a.dest_path) return fail('VALIDATION_ERROR', '保存先が指定されていない');
          if (!this.folders.has(a.dest_path)) return fail('NOT_FOUND', `保存先フォルダが存在しない: ${a.dest_path}`);
          if (a.dest_path === this.unknownRel()) return fail('PATH_OUT_OF_ROOT', '該当なし保存先は通常の保存先に使えない');
          if (it.filename.includes('_locked')) return fail('INTERNAL', 'ファイルが他のプロセスに使用されており移動できない');
          const { opId } = this.moveItem(it, 'save', a.dest_path);
          return { item_id: a.item_id, ok: true, operation_id: opId, dest_path: `${a.dest_path}/${it.filename}` };
        }
        case 'save_unknown': {
          if (!this.settings.paths.unknown_dest) return fail('UNKNOWN_DEST_NOT_SET', '該当なし保存先が未設定。設定画面で指定する');
          if (it.filename.includes('_locked')) return fail('INTERNAL', 'ファイルが他のプロセスに使用されており移動できない');
          const { opId } = this.moveItem(it, 'save_unknown', '');
          return { item_id: a.item_id, ok: true, operation_id: opId, dest_path: it.filename };
        }
      }
    });
    return { results };
  }

  listOperations(page: number, pageSize: number) {
    const items = this.ops.slice((page - 1) * pageSize, page * pageSize).map(({ snapshot: _s, dest_folder: _d, blockedReason: _b, ...o }) => ({ ...o }));
    return { items, total: this.ops.length };
  }

  undo(opId: string) {
    const op = this.ops.find((o) => o.id === opId);
    if (!op) throw new MockHttpError(404, 'NOT_FOUND', `操作 ${opId} は存在しない`);
    if (op.undone) throw new MockHttpError(409, 'UNDO_NOT_POSSIBLE', 'すでに取り消し済み');
    if (op.blockedReason) throw new MockHttpError(409, 'UNDO_NOT_POSSIBLE', op.blockedReason);
    op.undone = true;
    op.undone_at = iso(Date.now());
    const it = this.moved.get(op.item_id) ?? op.snapshot;
    this.moved.delete(op.item_id);
    const restored: MockItem = { ...op.snapshot, blob: it.blob };
    this.items.set(restored.id, restored);
    if (op.type === 'save') this.counts.set(op.dest_folder, Math.max(0, (this.counts.get(op.dest_folder) ?? 1) - 1));
    const { snapshot: _s, dest_folder: _d, blockedReason: _b, ...pub } = op;
    return { operation: { ...pub }, item_id: op.item_id, restored_filename: op.src_filename };
  }
}
