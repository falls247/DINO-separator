import { delay, http, HttpResponse, sse } from 'msw';
import type { SettingsBody } from '../api/types';
import { sampleSvg } from './images';
import { hashString } from './rng';
import { MockDb, MockHttpError, parseOptions } from './state';

export const db = new MockDb(parseOptions(typeof location !== 'undefined' ? location.search : '', import.meta.env as Record<string, string | undefined>), typeof localStorage !== 'undefined' ? localStorage : undefined);

type Resolver = (ctx: { request: Request; params: Record<string, string | readonly string[] | undefined> }) => Promise<unknown> | unknown;

/** 例外を `{code, message}` のエラー応答へ変換し、少しだけ遅延させる。 */
function wrap(fn: Resolver) {
  return async (ctx: Parameters<Resolver>[0]) => {
    await delay(30);
    try {
      return HttpResponse.json((await fn(ctx)) as never);
    } catch (e) {
      if (e instanceof MockHttpError) return HttpResponse.json({ code: e.code, message: e.message }, { status: e.status });
      return HttpResponse.json({ code: 'INTERNAL', message: String(e) }, { status: 500 });
    }
  };
}

const str = (v: unknown) => String(Array.isArray(v) ? v[0] : v);

function imageResponse(id: string, thumb: boolean) {
  const it = db.findImage(id);
  if (!it) return HttpResponse.json({ code: 'NOT_FOUND', message: '画像が存在しない' }, { status: 404 });
  const headers = { 'Cache-Control': 'private, max-age=60' };
  if (it.blob) return new HttpResponse(it.blob.data, { headers: { ...headers, 'Content-Type': it.blob.type } });
  return new HttpResponse(sampleSvg(it.id, it.width, it.height, it.filename, thumb ? 256 : undefined), { headers: { ...headers, 'Content-Type': 'image/svg+xml' } });
}

export const handlers = [
  http.get('/api/settings', wrap(() => db.getSettings())),
  http.put('/api/settings', wrap(async ({ request }) => db.putSettings((await request.json()) as SettingsBody))),

  http.get('/api/library/tree', wrap(() => db.getTree())),
  http.put('/api/library/exclusions', wrap(async ({ request }) => db.putExclusions(((await request.json()) as { excluded: string[] }).excluded))),
  http.post('/api/library/folders', wrap(async ({ request }) => {
    const b = (await request.json()) as { parent: string; name: string };
    return db.createFolder(b.parent, b.name);
  })),

  http.get('/api/train/summary', wrap(() => db.trainSummary())),
  http.get('/api/train/heads', wrap(() => db.trainHeads())),
  http.post('/api/train', wrap(() => ({ job_id: db.startTrain() }))),
  http.get('/api/models', wrap(() => db.listModels())),
  http.get('/api/models/:version', wrap(({ params }) => db.getModel(Number(params.version)))),
  http.get('/api/models/:version/cv-results', wrap(({ params, request }) => {
    const u = new URL(request.url);
    return db.cvResults(Number(params.version), u.searchParams.get('truth'), u.searchParams.get('predicted'), Number(u.searchParams.get('page') ?? 1), Number(u.searchParams.get('page_size') ?? 50));
  })),
  // 内容のハッシュで引く。一部は学習後に移動・削除された画像として 404 を返す
  http.get('/api/library-images/:sha/thumb', ({ params }) => {
    const sha = str(params.sha);
    if (hashString(sha) % 7 === 0) return HttpResponse.json({ code: 'NOT_FOUND', message: '画像が存在しない' }, { status: 404 });
    return new HttpResponse(sampleSvg(sha, 320, 240, sha.slice(0, 8), 256), { headers: { 'Content-Type': 'image/svg+xml', 'Cache-Control': 'private, max-age=60' } });
  }),
  http.post('/api/models/:version/activate', wrap(({ params }) => db.activateModel(Number(params.version)))),

  http.get('/api/inbox', wrap(({ request }) => db.list(new URL(request.url).searchParams))),
  http.post('/api/inbox/upload', wrap(async ({ request }) => {
    const form = await request.formData();
    const files = form.getAll('files').filter((f): f is File => f instanceof File);
    return db.upload(files.map((f) => ({ name: f.name, type: f.type, size: f.size, blob: f })));
  })),
  http.post('/api/inbox/rescan', wrap(() => db.rescan())),
  http.post('/api/classify', wrap(async ({ request }) => {
    const b = (await request.json().catch(() => ({}))) as { item_ids?: string[] | null };
    return { job_id: db.startClassify(b.item_ids ?? null) };
  })),

  http.post('/api/items/actions', wrap(async ({ request }) => db.runActions(((await request.json()) as { actions: never[] }).actions))),
  http.get('/api/operations', wrap(({ request }) => {
    const sp = new URL(request.url).searchParams;
    return db.listOperations(Number(sp.get('page') ?? 1), Number(sp.get('page_size') ?? 50));
  })),
  http.post('/api/operations/:id/undo', wrap(({ params }) => db.undo(str(params.id)))),

  http.get('/api/jobs', wrap(() => db.activeJobs())),
  http.get('/api/jobs/latest', wrap(({ request }) => db.latestJob(new URL(request.url).searchParams.get('kind') ?? ''))),
  http.post('/api/jobs/:id/seen', wrap(({ params }) => db.markJobSeen(str(params.id)))),
  http.get('/api/jobs/:id', wrap(({ params }) => db.getJob(str(params.id)))),
  http.post('/api/jobs/:id/cancel', wrap(({ params }) => db.cancelJob(str(params.id)))),
  sse<{ job: string }>('/api/jobs/:id/events', ({ client, params }) => {
    if (!db.options.sse) {
      client.error();
      return;
    }
    const id = str(params.id);
    const timers: ReturnType<typeof setInterval>[] = [];
    const stop = () => timers.forEach(clearInterval);
    const push = () => {
      try {
        const job = db.getJob(id);
        client.send({ event: 'job', data: JSON.stringify(job) });
        if (job.state === 'succeeded' || job.state === 'failed') {
          stop();
          client.close();
        }
      } catch {
        stop();
        client.error();
      }
    };
    push();
    timers.push(setInterval(push, 250));
  }),

  http.get('/api/images/:id/thumb', ({ params }) => imageResponse(str(params.id), true)),
  // 学習画像のサムネイル（sha256 指定）。モックでは sha を ID 代わりにサンプル SVG を返す
  http.get('/api/images/:id/full', ({ params }) => imageResponse(str(params.id), false)),
];
