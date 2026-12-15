import { useState } from 'react';
import { Button, inputCls } from '../../components/ui';

/** 除外パスを正解ルートからの相対パス（posix、前後のスラッシュなし）にそろえ、重複を除いて並べる。 */
export function normalizeExcluded(paths: readonly string[]): string[] {
  const out = paths.map((p) => p.trim().replace(/\\/g, '/').replace(/^\/+|\/+$/g, '')).filter(Boolean);
  return [...new Set(out)].sort();
}

/**
 * 学習の対象外フォルダ（training.excluded）の編集欄。ツリーの読み込みを待たずに入力できる。
 * suggestions（ツリーのフォルダ一覧）は読み込み済みのときだけ入力候補に出す。検証はバックエンドが行う。
 */
export function ExclusionsField({ value, onChange, suggestions }: { value: readonly string[]; onChange: (next: string[]) => void; suggestions?: readonly string[] }) {
  const [text, setText] = useState('');
  const add = () => {
    const [p] = normalizeExcluded([text]);
    if (!p) return;
    onChange(normalizeExcluded([...value, p]));
    setText('');
  };
  return (
    <div className="space-y-1.5">
      {value.length === 0 ? (
        <p className="text-xs text-muted">対象外のフォルダはない</p>
      ) : (
        <ul className="space-y-1" aria-label="対象外のフォルダ">
          {value.map((p) => (
            <li key={p} className="flex items-center gap-2">
              <span className="min-w-0 flex-1 truncate font-mono">{p}</span>
              <Button aria-label={`${p} を対象外から外す`} onClick={() => onChange(value.filter((x) => x !== p))}>削除</Button>
            </li>
          ))}
        </ul>
      )}
      <div className="flex gap-2">
        <input
          aria-label="対象外に追加するフォルダ"
          list="excluded-suggestions"
          placeholder="例：作業中/下書き"
          className={`${inputCls} w-full font-mono`}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              e.preventDefault();
              add();
            }
          }}
        />
        <Button disabled={!text.trim()} onClick={add}>追加</Button>
      </div>
      {suggestions && suggestions.length > 0 && (
        <datalist id="excluded-suggestions">
          {suggestions.filter((s) => !value.includes(s)).map((s) => <option key={s} value={s} />)}
        </datalist>
      )}
    </div>
  );
}
