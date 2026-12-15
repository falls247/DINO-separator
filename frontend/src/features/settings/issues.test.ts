import { describe, expect, it } from 'vitest';
import { parseIssues } from './issues';

describe('設定のエラー・警告の分解', () => {
  it('[section.key] ごとに分け、欄を特定できないものは general へ', () => {
    const r = parseIssues(['[paths.library_root] folder does not exist: /a; [paths.temp_dir] folder does not exist: /b; [paths] bad; 括弧なし']);
    expect(r.byKey['paths.library_root']).toEqual(['folder does not exist: /a']);
    expect(r.byKey['paths.temp_dir']).toEqual(['folder does not exist: /b']);
    expect(r.general).toEqual(['bad', '括弧なし']);
  });
});
