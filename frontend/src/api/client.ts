import type {
  CvResultsPage,
  InboxList,
  InboxQuery,
  Job,
  ItemAction,
  ItemActionResult,
  LibraryTree,
  ModelDetail,
  ModelSummary,
  Operation,
  SettingsBody,
  SettingsResponse,
  TrainHeads,
  TrainSummary,
  UndoResponse,
  UploadResult,
} from './types';

/** エラー本文は `{code, message}`（AppError）または FastAPI の `{detail}`（422）。両方を吸収する。 */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  constructor(status: number, code: string, message: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
  }
}

export function errorMessage(e: unknown): string {
  if (e instanceof ApiError) return e.message;
  if (e instanceof Error) return e.message;
  return String(e);
}

async function parseError(res: Response): Promise<ApiError> {
  let code = 'HTTP_ERROR';
  let message = `HTTP ${res.status}`;
  try {
    const body: unknown = await res.json();
    if (body && typeof body === 'object') {
      const b = body as Record<string, unknown>;
      if (typeof b.code === 'string') code = b.code;
      if (typeof b.message === 'string') message = b.message;
      else if (typeof b.detail === 'string') message = b.detail;
      else if (Array.isArray(b.detail)) {
        code = 'VALIDATION_ERROR';
        message = b.detail
          .map((d) => (d && typeof d === 'object' && 'msg' in d ? String((d as { msg: unknown }).msg) : String(d)))
          .join(' / ');
      }
    }
  } catch {
    /* 本文なし */
  }
  return new ApiError(res.status, code, message);
}

async function request<T>(method: string, path: string, body?: unknown, form?: FormData): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, {
      method,
      headers: body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
      body: form ?? (body !== undefined ? JSON.stringify(body) : undefined),
    });
  } catch {
    throw new ApiError(0, 'NETWORK', 'サーバーに接続できない');
  }
  if (!res.ok) throw await parseError(res);
  return (await res.json()) as T;
}

function qs(params: Record<string, string | number | undefined>): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== '') sp.set(k, String(v));
  const s = sp.toString();
  return s ? `?${s}` : '';
}

// 画像は1時間キャッシュされる（Cache-Control）。temp で同じ名前のまま中身が変わっても項目 ID は変わらないため、
// 内容のハッシュを URL に付けて別の URL にする（付けないと古い画像が出たままになる）。
type ImageKey = { id: string; sha256: string };
const imagePath = (it: ImageKey, kind: 'thumb' | 'full') =>
  `/api/images/${encodeURIComponent(it.id)}/${kind}?v=${encodeURIComponent(it.sha256.slice(0, 16))}`;
/** 正解ルートの画像のサムネイル（内容のハッシュで引く。パスは渡さない）。 */
export const libraryThumbUrl = (sha256: string) => `/api/library-images/${encodeURIComponent(sha256)}/thumb`;
export const imageUrl = {
  thumb: (it: ImageKey) => imagePath(it, 'thumb'),
  full: (it: ImageKey) => imagePath(it, 'full'),
};

export const api = {
  getSettings: () => request<SettingsResponse>('GET', '/api/settings'),
  /** 本文は SettingsBody を直接送る（`{settings: ...}` で包まない）。全置換。 */
  putSettings: (body: SettingsBody) => request<SettingsResponse>('PUT', '/api/settings', body),

  getTree: () => request<LibraryTree>('GET', '/api/library/tree'),
  putExclusions: (excluded: string[]) => request<{ excluded: string[] }>('PUT', '/api/library/exclusions', { excluded }),
  createFolder: (parent: string, name: string) =>
    request<{ path: string; created: boolean }>('POST', '/api/library/folders', { parent, name }),

  getTrainSummary: () => request<TrainSummary>('GET', '/api/train/summary'),
  getTrainHeads: () => request<TrainHeads>('GET', '/api/train/heads'),
  startTrain: () => request<{ job_id: string }>('POST', '/api/train'),
  listModels: () => request<ModelSummary[]>('GET', '/api/models'),
  getModel: (version: number) => request<ModelDetail>('GET', `/api/models/${version}`),
  getCvResults: (version: number, q: { truth: string; predicted: string; page: number; page_size?: number }) =>
    request<CvResultsPage>('GET', `/api/models/${version}/cv-results${qs({ ...q })}`),
  activateModel: (version: number) => request<ModelSummary>('POST', `/api/models/${version}/activate`),

  listInbox: (q: InboxQuery) => request<InboxList>('GET', `/api/inbox${qs({ ...q })}`),
  upload: (files: File[]) => {
    const fd = new FormData();
    for (const f of files) fd.append('files', f);
    return request<{ results: UploadResult[] }>('POST', '/api/inbox/upload', undefined, fd);
  },
  rescan: () => request<{ added: number; removed: number; total: number }>('POST', '/api/inbox/rescan'),
  startClassify: (itemIds: string[] | null) => request<{ job_id: string }>('POST', '/api/classify', { item_ids: itemIds }),

  runActions: (actions: ItemAction[]) => request<{ results: ItemActionResult[] }>('POST', '/api/items/actions', { actions }),
  listOperations: (page: number, pageSize: number) =>
    request<{ items: Operation[]; total: number }>('GET', `/api/operations${qs({ page, page_size: pageSize })}`),
  undo: (operationId: string) => request<UndoResponse>('POST', `/api/operations/${encodeURIComponent(operationId)}/undo`),

  getJob: (id: string) => request<Job>('GET', `/api/jobs/${encodeURIComponent(id)}`),
  /** 実行中・待機中のジョブ（終わったジョブは返さない）。再読み込み後に進捗へ戻るために使う。 */
  listActiveJobs: () => request<Job[]>('GET', '/api/jobs'),
  /** kind ごとの直近の終了ジョブ（成功・失敗・中止・再起動による中断）。なければ null。 */
  getLatestJob: (kind: 'train' | 'classify') => request<Job | null>('GET', `/api/jobs/latest${qs({ kind })}`),
  /** 終わったジョブの結果を表示済みにする（サーバー側に持つ。次回の起動時トーストを出さない）。 */
  markJobSeen: (id: string) => request<Job>('POST', `/api/jobs/${encodeURIComponent(id)}/seen`),
  /** 中止を求める。実行中のジョブは次の区切りで止まる（応答の時点では running のことがある）。 */
  cancelJob: (id: string) => request<Job>('POST', `/api/jobs/${encodeURIComponent(id)}/cancel`),
};

/** 設定は全置換 API。常に最新を取得してから変更を重ね、古いフォームによる上書きを防ぐ。 */
export async function patchSettings(mutate: (s: SettingsBody) => SettingsBody): Promise<SettingsResponse> {
  const cur = await api.getSettings();
  return api.putSettings(mutate(structuredClone(cur.settings)));
}
