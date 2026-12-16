import { describe, expect, it } from 'vitest';
import type { Job } from '../api/types';
import { progressFacts } from './jobProgress';

const base = { computed: 0, cached: 0, failed: 0, bytes_done: 0, bytes_total: 0 };

describe('進捗の内訳', () => {
  it('走査の一覧作成・ハッシュ計算と、特徴抽出の内訳・速度・残り時間を出す', () => {
    const listing: Job['progress'] = { done: 1200, total: 0, phase: 'scan', detail: { ...base, stage: 'listing' } };
    expect(progressFacts(listing)).toEqual(['一覧を作成中：画像 1,200 枚']);

    const hashing: Job['progress'] = { done: 10, total: 40, phase: 'scan', detail: { ...base, stage: 'hashing', todo: 40, computed: 9, cached: 500, failed: 1, bytes_done: 2.5e9, bytes_total: 10e9, rate: 18e6, rate_unit: 'bytes', eta_s: 7 * 60 } };
    expect(progressFacts(hashing)).toEqual(['ハッシュ計算 9 枚', '計算済み 500 枚（対象外）', '2.5 GB / 10.0 GB', '失敗 1 枚', '18.0 MB/秒', '残り 約 7 分']);

    const extract: Job['progress'] = { done: 9100, total: 96000, phase: 'extract', detail: { ...base, todo: 87000, computed: 100, cached: 9000, rate: 5, rate_unit: 'items', eta_s: 86900 / 5 } };
    expect(progressFacts(extract)).toEqual(['新規計算 100 / 87,000 枚', 'キャッシュ済み 9,000 枚', '5.0 枚/秒', '残り 約 4 時間 50 分']);

    expect(progressFacts({ done: 1, total: 5, phase: 'fit', detail: null })).toEqual([]);
  });
});
