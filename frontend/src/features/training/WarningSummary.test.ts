import { describe as d, expect, it } from 'vitest';
import { groupWarnings } from './WarningSummary';

d('groupWarnings', () => {
  it('学習器の重複警告をフォルダ単位に集計し日本語にする', () => {
    const g = groupWarnings([
      { code: 'DUPLICATES', path: 'A/x', message: 'identical image already used' },
      { code: 'DUPLICATES', path: 'A/x', message: 'identical image already used' },
      { code: 'DUPLICATES', path: 'A/x', message: 'identical image also in B; ignored here' },
      { code: 'FEW_IMAGES', path: 'C', message: '3 images (< 5); stage2 uses kNN' },
      { code: 'FEW_IMAGES', path: 'D', message: '4 images (< 5); accuracy may be low' },
    ]);
    expect(g.map((x) => x.code)).toEqual(['FEW_IMAGES', 'DUPLICATES']);
    expect(g[1]?.paths).toEqual([{ path: 'A/x', items: [{ text: '同じフォルダ内で重複', n: 2 }, { text: '「B」と重複（こちらは除外）', n: 1 }] }]);
    expect(g[0]?.paths[0]?.items[0]?.text).toBe('3 枚（5 枚未満）');
    expect(g[0]?.paths[1]?.items[0]?.text).toBe('4 枚（5 枚未満）'); // 一括判定（head = mlp）の文言
  });

  it('要約の警告は先頭のフォルダ名を除いて表示する', () => {
    const g = groupWarnings([{ code: 'DUPLICATES', path: 'A', message: 'A: 重複画像 3 枚' }]);
    expect(g[0]?.paths[0]?.items[0]?.text).toBe('重複画像 3 枚');
  });
});
