import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { useState } from 'react';
import { describe, expect, it } from 'vitest';
import { ExclusionsField } from './ExclusionsField';

function Harness({ initial, onValue }: { initial: string[]; onValue: (v: string[]) => void }) {
  const [v, setV] = useState(initial);
  return (
    <ExclusionsField
      value={v}
      onChange={(next) => {
        setV(next);
        onValue(next);
      }}
    />
  );
}

describe('対象外フォルダの欄', () => {
  it('入力した相対パスをそろえて追加し、削除できる', async () => {
    const user = userEvent.setup();
    let last: string[] = [];
    render(<Harness initial={['B']} onValue={(v) => (last = v)} />);
    const input = screen.getByLabelText('対象外に追加するフォルダ');

    await user.type(input, '\\作業中\\下書き/{Enter}');
    expect(last).toEqual(['B', '作業中/下書き']);
    expect((input as HTMLInputElement).value).toBe('');

    await user.type(input, 'B');
    await user.click(screen.getByRole('button', { name: '追加' }));
    expect(last).toEqual(['B', '作業中/下書き']); // 重複は増えない

    await user.click(screen.getByRole('button', { name: 'B を対象外から外す' }));
    expect(last).toEqual(['作業中/下書き']);
  });
});
