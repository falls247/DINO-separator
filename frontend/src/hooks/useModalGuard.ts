import { useEffect } from 'react';
import { useUi } from '../stores';

/** マウント中はモーダルが開いているものとして扱い、受信箱のホットキーを止める。 */
export function useModalGuard() {
  useEffect(() => {
    useUi.getState().openModal();
    return () => useUi.getState().closeModal();
  }, []);
}
