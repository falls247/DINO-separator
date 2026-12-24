import { useState } from 'react';
import { errorMessage } from '../../api/client';
import { useSaveSettings, useSettings, useTrainHeads, useTrainSummary } from '../../api/queries';
import type { SettingsBody, TrainHeads } from '../../api/types';
import { inputCls } from '../../components/ui';
import { toast } from '../../stores';

export type Head = NonNullable<SettingsBody['classifier']['head']>;

/**
 * 学習方法の表示名・要約・説明。表示名はモデルの方式名（MLP、Transformer など）を先頭に出し、どの方式か判別できるようにする。
 * 方式名だけでは初めて見る人に分からないので、要約（何をどう見分けるか）と説明を名前の下に出し、略称は説明の中で補う（既定は選択中の方法だけ。「説明文表示」で全方法）。
 * 「従来」「新方式」のような経緯を知らないと分からない呼び方はしない。層の数は `ml/view_heads.py`・`ml/patch_heads.py` の既定値と揃える。
 */
export const HEAD_LABEL: Record<Head, string> = {
  mlp: 'MLP（既定）',
  logreg: 'ロジスティック回帰（2段階）',
  view_mean: '平均プーリング＋線形',
  view_attn: 'Attention MIL（ゲート付き）',
  view_mvt: 'Transformer（Multi-View、2層）',
  view_mvt_xy: 'Transformer（Multi-View＋タイル座標、2層）',
  patch_mean: 'パッチ平均＋線形',
  patch_xattn: 'Cross-Attention Transformer（1層）',
  patch_xattn2: 'Cross-Attention Transformer（2層）',
  hierarchical: '階層型 Transformer（実験・4トークン）',
  hierarchical_1: '階層型 Transformer（実験・1トークン）',
  hierarchical_mean: '階層型 Attention 平均（実験）',
};
/** 名前の下に出す、方式の中身の要約。 */
export const HEAD_SUMMARY: Record<Head, string> = {
  mlp: 'すべての振り分け先を一度に判定',
  logreg: '分類対象、振り分け先の順に2段階で判定',
  view_mean: '全体とタイルの平均で判定',
  view_attn: '全体とタイルに重みを付けて判定',
  view_mvt: '全体とタイルを見比べて判定',
  view_mvt_xy: '全体とタイルを位置も含めて見比べて判定',
  patch_mean: '画像の細部（パッチ）の平均で判定',
  patch_xattn: '画像の細部（パッチ）から注目する所を選んで判定',
  patch_xattn2: '画像の細部（パッチ）から注目する所を2段階で選んで判定',
  hierarchical: '各ビューの細部を抽出し位置とともに統合',
  hierarchical_1: '各ビューの細部を1トークンにまとめて統合',
  hierarchical_mean: '各ビューの細部を抽出して平均',
};
export const HEAD_DESCRIPTION: Record<Head, string> = {
  mlp: 'すべての振り分け先（サブフォルダを含む保存先）を、1つのニューラルネット（MLP：多層パーセプトロン。隠れ層 1 層）で一度に見分ける。正解率を優先するときの標準の選択。',
  logreg: 'まず分類対象（最上位のフォルダ）を見分け、次にその中の振り分け先を見分ける。GPU がなくても学習できる。MLP より正解率が下がることがある。',
  view_mean: '画像全体と、画像を重なりのある格子に切った領域（タイル）の特徴を平均して、画像1枚として学習する。タイルをまとめる方法の中で最も単純で、ほかの方法と比べる基準になる。',
  view_attn: '判定の手がかりになるタイルほど大きな重みで合わせる（重みも学習する。MIL：Multiple Instance Learning、複数の領域から画像1枚の正解を学ぶ方法）。写っている物が画像の一部にだけあるときに向く。',
  view_mvt: '画像全体とタイルの特徴を互いに参照させてから判定する（Transformer という仕組みを 2 層重ねる）。タイルどうしの関係も手がかりにする。',
  view_mvt_xy: '「Transformer（Multi-View、2層）」に、各タイルが画像のどこにあるか（位置）を加える。',
  patch_mean: '画像を 16 画素四方の小区画（パッチ）に分けた特徴を格子にまとめて保存し、その平均と画像全体の特徴で判定する。パッチを使う方法の中で最も単純で、比べる基準になる。',
  patch_xattn: 'パッチの格子から、判定に使う所を学習した 8 個の「注目」で選び出して判定する（Cross-Attention という仕組み。1 層）。細部の違いで見分けたいときに向く。',
  patch_xattn2: '「Cross-Attention Transformer（1層）」の選び出しを 2 層に重ねる。学習に時間がかかる。',
  hierarchical: '全体画像とタイルのパッチから各4個の特徴を取り出し、位置とともに統合する。比較検証中。',
  hierarchical_1: '階層型 Transformer の局所トークンを1個にした比較用。',
  hierarchical_mean: '各ビューの局所特徴を平均する比較用。',
};

/** 選択欄の並びとまとまり。見出しは入力の単位（全体画像／全体画像＋タイル／パッチ）で分ける。 */
export const HEAD_GROUPS: { label: string; heads: Head[] }[] = [
  { label: '入力：全体画像の特徴', heads: ['mlp', 'logreg'] },
  { label: '入力：全体画像＋タイル（タイル統合。タイルが必要）', heads: ['view_mean', 'view_attn', 'view_mvt', 'view_mvt_xy'] },
  { label: '入力：パッチ（全体画像の細部。タイルは使わない）', heads: ['patch_mean', 'patch_xattn', 'patch_xattn2'] },
  { label: '入力：全体画像＋タイルのパッチ（実験）', heads: ['hierarchical', 'hierarchical_1', 'hierarchical_mean'] },
];
export const ALL_HEADS: Head[] = HEAD_GROUPS.flatMap((g) => g.heads);

const isHierarchicalHead = (h: Head): boolean => h.startsWith('hierarchical');
export const isPatchHead = (h: Head): boolean => h.startsWith('patch_') || isHierarchicalHead(h);
const isViewHead = (h: Head): boolean => h.startsWith('view_') || isHierarchicalHead(h);
/** 分類（推論）にも torch を使う方法。 */
export const torchToClassify = (h: Head): boolean => h === 'view_mvt' || h === 'view_mvt_xy' || isPatchHead(h);
/** 選択欄の選択肢の文字列。分類にも torch が要る方法はそのことを名前の後ろに付ける（版の記録の表示名には付けない）。 */
export const headOptionLabel = (h: Head): string => (torchToClassify(h) ? `${HEAD_LABEL[h]}・分類にも torch` : HEAD_LABEL[h]);

/** パッチ格子の選択肢（各軸この数以下に縮めて保存する）。 */
export const PATCH_GRID_CHOICES = [8, 16] as const;
const DEFAULT_PATCH_CHANNELS = 1024; // 既定のモデル（ViT-L/16）の値。取得前の見積もりに使う

/** パッチ格子 1 枚の容量の上限（float16）。 */
export const patchBytes = (grid: number, channels: number): number => grid * grid * channels * 2;

export function fmtSize(n: number): string {
  if (n >= 1024 ** 3) return `${(n / 1024 ** 3).toFixed(1)} GiB`;
  if (n >= 1024 ** 2) return `${(n / 1024 ** 2).toFixed(1)} MiB`;
  return `${Math.max(1, Math.round(n / 1024))} KiB`;
}

/** 学習方法ごとの、必要なものの一覧（説明の下に出す）。 */
export function headNeeds(h: Head): string[] {
  const out: string[] = [];
  if (h === 'logreg') out.push('GPU・torch は不要');
  else out.push(torchToClassify(h) ? '学習と分類に torch が必要（GPU 推奨。なければ CPU で動くが遅い）' : '学習に torch が必要（GPU 推奨。なければ CPU で動くが遅い）');
  if (isViewHead(h)) out.push('「タイルも学習に使う」をオンにする');
  if (isPatchHead(h)) out.push(...(isHierarchicalHead(h) ? [] : ['「タイルも学習に使う」をオフにする']), 'パッチを保存する空き容量');
  return out;
}

/** パッチを使う方法のまとまりに出す、容量の目安。 */
export function patchStorageNote(grid: number, channels: number, nImages: number | null, views = 1): string {
  const per = patchBytes(grid, channels) * views;
  const total = nImages != null ? `、この正解フォルダ（${nImages.toLocaleString()} 枚）で約 ${fmtSize(per * nImages)}` : '';
  return `パッチは特徴とは別に保存する。格子 ${grid}×${grid} で 1 枚あたり最大 約 ${fmtSize(per)}${total}。最初の学習で全画像のパッチを抽出する（受信箱の画像も分類のときに抽出する）`;
}

/** 版の学習方法の表示名。学習方法を記録していない古い版は、すべてロジスティック回帰（2段階）で学習したもの。 */
export const headLabel = (head: Head | null | undefined): string => HEAD_LABEL[head ?? 'logreg'] ?? String(head);

/** 版の記録のパッチ格子の表示。パッチを使わない版（null）は出さない。 */
export const patchLabel = (grid: number | null | undefined): string | null => (grid == null ? null : `パッチ格子：${grid}×${grid}`);

function useHead(): { head: Head; patchGrid: number; ready: boolean } {
  const settings = useSettings();
  const c = settings.data?.settings.classifier;
  return { head: c?.head ?? 'mlp', patchGrid: c?.patch_grid ?? 16, ready: !!settings.data };
}

/** 選択中の学習方法を今の設定・環境で学習できない理由。分からない（取得前）・学習できるなら null。 */
export function useHeadProblem(): string | null {
  const { head } = useHead();
  const heads = useTrainHeads();
  const st = heads.data?.heads.find((h) => h.head === head);
  return st && !st.available ? (st.reason ?? '今の設定・環境では学習できない') : null;
}

/** 学習方法の選択欄。選ぶとその場で設定（classifier.head）に保存し、次の学習から使う。 */
export function HeadSelect({ disabled }: { disabled: boolean }) {
  const { head, ready } = useHead();
  const save = useSaveSettings();
  return (
    <label className="flex items-center gap-1.5 text-xs text-muted">
      学習方法
      <select
        aria-label="学習方法"
        aria-describedby="head-description"
        className={`${inputCls} !w-auto !py-1`}
        value={head}
        disabled={disabled || !ready || save.isPending}
        onChange={(e) => {
          const next = e.target.value as Head;
          save.mutate((s) => ({ ...s, classifier: { ...s.classifier, head: next } }), {
            onError: (err) => toast.error(`学習方法を保存できなかった：${errorMessage(err)}`),
          });
        }}
      >
        {HEAD_GROUPS.map((g) => (
          <optgroup key={g.label} label={g.label}>
            {g.heads.map((h) => (
              <option key={h} value={h}>
                {headOptionLabel(h)}
              </option>
            ))}
          </optgroup>
        ))}
      </select>
    </label>
  );
}

/** パッチ格子の選択欄（パッチを使う方法を選んでいるときだけ出す）。選ぶとその場で classifier.patch_grid を保存する。 */
export function PatchGridSelect({ disabled, channels, views = 1 }: { disabled: boolean; channels: number; views?: number }) {
  const { patchGrid, ready } = useHead();
  const save = useSaveSettings();
  const choices = [...new Set<number>([...PATCH_GRID_CHOICES, patchGrid])].sort((a, b) => a - b);
  return (
    <label className="flex items-center gap-1.5 text-xs text-muted">
      パッチ格子
      <select
        aria-label="パッチ格子"
        className={`${inputCls} !w-auto !py-1`}
        value={patchGrid}
        disabled={disabled || !ready || save.isPending}
        onChange={(e) => {
          const next = Number(e.target.value);
          save.mutate((s) => ({ ...s, classifier: { ...s.classifier, patch_grid: next } }), {
            onError: (err) => toast.error(`パッチ格子を保存できなかった：${errorMessage(err)}`),
          });
        }}
      >
        {choices.map((g) => (
          <option key={g} value={g}>
            {g}×{g}（1 枚あたり最大 約 {fmtSize(patchBytes(g, channels) * views)}）
          </option>
        ))}
      </select>
    </label>
  );
}

function environmentNote(data: TrainHeads | undefined): string | null {
  if (!data) return null;
  if (!data.torch_available) return 'この環境には torch がない。使えるのはロジスティック回帰（2段階）だけ';
  return data.gpu_available ? 'この環境では GPU を学習に使える' : 'この環境では GPU を使えない（torch を使う方法は CPU で学習するので遅い）';
}

/** 1 つの学習方法の名前・要約・説明・必要なもの。選択中でない方法は、学習できない理由も付ける（選択中の方法の理由は警告で出す）。 */
function HeadItem({ h, selected, st }: { h: Head; selected: boolean; st: TrainHeads['heads'][number] | undefined }) {
  return (
    <li className={selected ? 'text-fg' : undefined}>
      <span className="block font-bold">
        {HEAD_LABEL[h]}
        {selected && '（選択中）'}
      </span>
      <span className="block pl-2">
        {HEAD_SUMMARY[h]}。{HEAD_DESCRIPTION[h]}
      </span>
      <span className="block pl-2">
        必要なもの：{headNeeds(h).join('／')}
        {st && !st.available && !selected && `（今は使えない：${st.reason ?? ''}）`}
      </span>
    </li>
  );
}

/** 選択中でない方法のうち、今は使えないものを理由ごとにまとめる（理由はまとまり単位で同じことが多いので、1 行に束ねて短くする）。 */
function unavailableByReason(data: TrainHeads | undefined, head: Head): { reason: string; heads: Head[] }[] {
  const byReason = new Map<string, Head[]>();
  for (const h of ALL_HEADS) {
    const st = data?.heads.find((x) => x.head === h);
    if (!st || st.available || h === head) continue;
    const reason = st.reason ?? '今の設定・環境では学習できない';
    byReason.set(reason, [...(byReason.get(reason) ?? []), h]);
  }
  return [...byReason].map(([reason, heads]) => ({ reason, heads }));
}

/**
 * 学習方法の説明。既定では選択中の方法の名前・要約・説明・必要なものだけを選択欄の下に出し（全方法ぶんは長いので）、
 * 「説明文表示」をオンにすると全方法の違いと必要なものを並べる（選び直すとその場で保存されるので、選ぶ前に読めるようにする）。
 * 「説明文表示」は画面の中だけの状態で保存しない（受信箱の表示切替と同じ）。
 * 選択中の方法を学習できない理由の警告、環境の注記、選択中でない方法を今は使えない理由は、どちらの表示でも出す。
 * パッチを使う方法を選んでいれば、パッチ格子の選択欄と容量の目安も出す。
 */
export function HeadDescription({ className = '', disabled = false }: { className?: string; disabled?: boolean }) {
  const [showAll, setShowAll] = useState(false);
  const { head, patchGrid, ready } = useHead();
  const heads = useTrainHeads();
  const summary = useTrainSummary();
  const problem = useHeadProblem();
  if (!ready) return null;
  const channels = heads.data?.patch_channels ?? DEFAULT_PATCH_CHANNELS;
  const nImages = summary.data?.n_images ?? null;
  const status = new Map((heads.data?.heads ?? []).map((h) => [h.head, h]));
  const env = environmentNote(heads.data);
  const free = heads.data?.free_bytes;
  const required = isPatchHead(head) && nImages != null ? patchBytes(patchGrid, channels) * nImages * (isHierarchicalHead(head) ? 9 : 1) : null;
  const unavailable = showAll ? [] : unavailableByReason(heads.data, head);
  const groups = showAll ? HEAD_GROUPS : HEAD_GROUPS.filter((g) => g.heads.includes(head)).map((g) => ({ ...g, heads: [head] }));
  return (
    <div className={`space-y-2 text-xs text-muted ${className}`}>
      <label className="flex w-fit items-center gap-1.5">
        <input type="checkbox" checked={showAll} onChange={(e) => setShowAll(e.target.checked)} />
        説明文表示（オンにすると、すべての学習方法の説明を並べる）
      </label>
      <div id="head-description" className="space-y-2">
        {problem && (
          <p role="alert" className="rounded-md bg-warn-soft px-2 py-1 text-warn">
            選択中の学習方法では学習を始められない：{problem}
          </p>
        )}
        {isPatchHead(head) && (
          <div className="space-y-1">
            <PatchGridSelect disabled={disabled} channels={channels} views={isHierarchicalHead(head) ? 9 : 1} />
            <p>
              画像の細部を、縦横それぞれ最大 {patchGrid} 個の区画にまとめて保存する。細かいほど容量が増える。
              {required != null && `この正解フォルダでは約 ${fmtSize(required)} 必要`}
              {required != null && free != null && `（データフォルダの空き：${fmtSize(free)}）`}
              {required != null && '。'}
            </p>
          </div>
        )}
        {env && <p>{env}</p>}
        {groups.map((g) => (
          <section key={g.label} aria-label={g.label}>
            <h4 className="font-bold">{g.label}</h4>
            {g.heads.some(isPatchHead) && <p className="pl-2">{patchStorageNote(patchGrid, channels, nImages, g.heads.some(isHierarchicalHead) ? 9 : 1)}</p>}
            <ul className="space-y-1 pl-2">
              {g.heads.map((h) => (
                <HeadItem key={h} h={h} selected={h === head} st={status.get(h)} />
              ))}
            </ul>
          </section>
        ))}
        {unavailable.length > 0 && (
          <ul aria-label="今は使えない学習方法" className="space-y-1">
            {unavailable.map((u) => (
              <li key={u.reason}>
                今は使えない：{u.heads.map((h) => HEAD_LABEL[h]).join('、')}（{u.reason}）
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
