import { SHORTCUTS } from '../features/inbox/keymap';
import { Dialog } from './Dialog';

export function ShortcutTable() {
  return (
    <table className="w-full">
      <tbody>
        {SHORTCUTS.map((s) => (
          <tr key={s.label} className="border-b border-border last:border-0">
            <td className="w-48 py-1.5 pr-3">
              <span className="inline-flex flex-wrap items-center gap-1">
                {s.keys.map((k, i) => (k === '+' || k === '/' ? <span key={i} className="text-muted">{k}</span> : <kbd key={i}>{k}</kbd>))}
              </span>
            </td>
            <td className="py-1.5">{s.label}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function KeyboardHelp({ onClose }: { onClose: () => void }) {
  return (
    <Dialog title="キーボード操作（受信箱・選別）" onClose={onClose} width="max-w-xl">
      <ShortcutTable />
      <p className="mt-3 text-xs text-muted">
        複数選択している場合、Enter・数字・H・U・F は選択中の画像すべてに適用する（2件以上は確認を挟む）。選択がなければ、枠で示した画像1件が対象。
      </p>
    </Dialog>
  );
}
