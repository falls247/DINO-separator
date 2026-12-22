import { describe, expect, it } from 'vitest';
import type { Job } from '../api/types';
import { jobSummary } from './LastJobResult';

const job = { kind: 'train', state: 'succeeded', result: { model_version: 4, n_images: 10, n_failed: 0 } } as unknown as Job;

describe('学習の結果の文', () => {
  it('作成した版が使用中なら、そのまま表示する', () => {
    expect(jobSummary(job, 4)).toContain('版 4 を使用中にした');
  });
  it('版を切り替えた後は、現在使用中の版を表示する', () => {
    expect(jobSummary(job, 3)).toBe('完了：版 4 を作成した（画像 10 枚、読み込み失敗 0 件）。現在は版 3 を使用中');
  });
});
