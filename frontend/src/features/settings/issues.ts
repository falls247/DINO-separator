export interface Issues {
  /** `section.key` ごとのメッセージ */
  byKey: Record<string, string[]>;
  /** 欄を特定できないもの（`[paths]` や括弧なし） */
  general: string[];
}

/** バックエンドの INVALID_SETTINGS・warnings は `; ` 区切りで、各要素の先頭に `[section.key]` が付く。 */
export function parseIssues(messages: readonly string[]): Issues {
  const out: Issues = { byKey: {}, general: [] };
  for (const m of messages) {
    for (const part of m.split(/;\s*/).map((p) => p.trim()).filter(Boolean)) {
      const mt = /^\[([A-Za-z0-9_]+\.[A-Za-z0-9_]+)\]\s*(.*)$/.exec(part);
      if (mt) (out.byKey[mt[1] as string] ??= []).push(mt[2] || part);
      else out.general.push(part.replace(/^\[[^\]]*\]\s*/, ''));
    }
  }
  return out;
}
