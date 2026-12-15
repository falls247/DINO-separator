export type Dir = 'left' | 'right' | 'up' | 'down';

export type Command =
  | { type: 'move'; dir: Dir; extend: boolean }
  | { type: 'save'; index: number } // 候補の番号（0 始まり）。Enter は 0
  | { type: 'hold' }
  | { type: 'saveUnknown' }
  | { type: 'openPicker' }
  | { type: 'undo' }
  | { type: 'toggleDetail' }
  | { type: 'selectAll' }
  | { type: 'toggleSelect' }
  | { type: 'escape' };

export interface KeyInfo {
  key: string;
  ctrlKey?: boolean;
  metaKey?: boolean;
  shiftKey?: boolean;
  altKey?: boolean;
}

const ARROWS: Record<string, Dir> = { ArrowLeft: 'left', ArrowRight: 'right', ArrowUp: 'up', ArrowDown: 'down' };

/** キー入力を受信箱のコマンドへ変換する純関数（入力欄・モーダル中の抑止は呼び出し側）。 */
export function resolveKey(e: KeyInfo): Command | null {
  const mod = !!(e.ctrlKey || e.metaKey);
  const k = e.key;
  if (e.altKey) return null;
  if (mod) {
    if (k.toLowerCase() === 'z' && !e.shiftKey) return { type: 'undo' };
    if (k.toLowerCase() === 'a') return { type: 'selectAll' };
    return null;
  }
  const dir = ARROWS[k];
  if (dir) return { type: 'move', dir, extend: !!e.shiftKey };
  if (k === 'Enter') return { type: 'save', index: 0 };
  if (/^[1-9]$/.test(k)) return { type: 'save', index: Number(k) - 1 };
  switch (k) {
    case 'h':
    case 'H':
      return { type: 'hold' };
    case 'u':
    case 'U':
      return { type: 'saveUnknown' };
    case 'f':
    case 'F':
      return { type: 'openPicker' };
    case ' ':
      return { type: 'toggleDetail' };
    case 'x':
    case 'X':
      return { type: 'toggleSelect' };
    case 'Escape':
      return { type: 'escape' };
    default:
      return null;
  }
}

export interface ShortcutDoc {
  keys: string[];
  label: string;
}

/** 画面内ヘルプと README に出すキーボード操作の一覧。 */
export const SHORTCUTS: ShortcutDoc[] = [
  { keys: ['←', '→', '↑', '↓'], label: '画像の移動' },
  { keys: ['Shift', '+', '←→↑↓'], label: '移動しながら範囲選択' },
  { keys: ['Enter'], label: '第1候補で保存' },
  { keys: ['1', '/', '2', '/', '3'], label: 'その番号の候補で保存' },
  { keys: ['H'], label: '保留（保留中の画像では保留解除）' },
  { keys: ['U'], label: '該当なしフォルダへ保存' },
  { keys: ['F'], label: 'フォルダ選択を開く（候補にない保存先）' },
  { keys: ['Ctrl', '+', 'Z'], label: '直前の操作を取り消す' },
  { keys: ['Space'], label: '拡大表示の切り替え' },
  { keys: ['X'], label: '選択の切り替え' },
  { keys: ['Ctrl', '+', 'A'], label: '全選択' },
  { keys: ['Esc'], label: '選択解除・拡大表示を閉じる' },
  { keys: ['?'], label: 'この一覧を表示' },
];
