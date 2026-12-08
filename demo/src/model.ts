import { clock, countsFor, type Join, type Recording, type Rule, RULES, type Stop, surahName, type Word, type Reference } from "./api";

/** What the page works out from a recording's words before drawing anything: the ayahs as
 *  they were recited, the lines of sound, the things worth checking by ear. */

const median = (values: number[]) => {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted.length ? sorted[sorted.length >> 1] : null;
};

export const GAP_S = 2.5; // a silence this long between words is a break in the recitation
export const PAUSE_S = 0.3; // a silence this long inside an ayah is shown as a pause
export const UNSURE = 0.5; // a word the model was less sure of than this is marked

export const unsure = (w: Word) => w.word > 0 && w.confidence < UNSURE;
export const refOf = (w: Word) => (w.word ? `${w.surah}:${w.ayah}:${w.word}` : "basmala");
export const ms = (seconds: number) => `${Math.round(seconds * 1000)} ms`;

/** A word in an ayah as recited. */
export type Entry = {
  index: number;
  word: Word;
  pause: number; // seconds of silence before the word, inside the ayah
  sign?: string | null; // the stopping sign written where that silence is; null for none, absent if not known
  tie: number; // the join that runs from this word into the next, as an index into the joins, or -1
};

/** Consecutive words of one ayah, as they were recited. A repeat starts a new block. */
export type Block = {
  key: string;
  surah: number;
  ayah: number;
  basmala: boolean;
  repeat: boolean;
  gapBefore: number; // seconds with no Quran in them since the block before
  missing: string; // words of the ayah skipped inside this stretch, as "words 15–17"
  start: number;
  end: number;
  words: Entry[];
};

/** For each word, the join that runs from it into the next word, or -1. */
export function tiesOf(words: Word[], joins: Join[]): Int32Array {
  const out = new Int32Array(words.length).fill(-1);
  joins.forEach((join, k) => {
    out[join.words[0]] = k;
  });
  return out;
}

export function blocksOf(words: Word[], ties: Int32Array, stops: Stop[] = []): Block[] {
  const blocks: Block[] = [];
  const stopped = new Map(stops.map((s) => [s.word, s]));
  words.forEach((word, index) => {
    const last = blocks.at(-1);
    const sameAyah = last && last.surah === word.surah && last.ayah === word.ayah && !word.repeat;
    const gap = index ? word.start - words[index - 1].end : word.start;
    const entry = { index, word, pause: 0, tie: ties[index] };
    if (last && sameAyah && gap < GAP_S) {
      last.words.push({ ...entry, pause: gap >= PAUSE_S ? gap : 0, sign: stopped.get(index - 1)?.sign });
      last.end = word.end;
      return;
    }
    blocks.push({
      key: `${index}:${word.surah}:${word.ayah}:${word.word}:${word.start}`,
      surah: word.surah,
      ayah: word.ayah,
      basmala: word.word === 0,
      repeat: word.repeat,
      gapBefore: gap >= GAP_S ? gap : 0,
      missing: "",
      start: word.start,
      end: word.end,
      words: [entry],
    });
  });
  for (const block of blocks) {
    const skipped: string[] = [];
    block.words.forEach(({ word }, k) => {
      const before = k ? block.words[k - 1].word.word : word.word;
      if (word.word - before > 1) skipped.push(word.word - before === 2 ? `word ${before + 1}` : `words ${before + 1}–${word.word - 1}`);
    });
    block.missing = skipped.join(", ");
  }
  return blocks;
}

/** What the reading column shows, in the order it was heard: ayahs, and between them the
 *  stretches that are not Quran or could not be placed. */
export type Row =
  | { kind: "ayah"; key: string; at: number; block: Block; opens: number } // opens: the surah this block begins, or 0
  | { kind: "note"; key: string; at: number; tone: "formula" | "undecided" | "gap"; text: string };

export function rowsOf(recording: Recording, blocks: Block[]): Row[] {
  const rows: Row[] = [];
  const notes: { from: number; to: number }[] = [];
  for (const [from, to] of recording.formulas ?? []) {
    notes.push({ from, to });
    rows.push({ kind: "note", key: `f${from}`, at: from, tone: "formula", text: `${clock(from)} to ${clock(to)} · an isti'adha or a closing formula, not part of the Quran` });
  }
  for (const piece of recording.pieces) {
    if (piece.words || !piece.could_be?.length) continue;
    notes.push({ from: piece.start, to: piece.end });
    const places = piece.could_be.map(([from, to]) => `${from}–${to.split(":")[2]}`).join(", ");
    rows.push({ kind: "note", key: `u${piece.start}`, at: piece.start, tone: "undecided", text: `${clock(piece.start)} to ${clock(piece.end)} · fits equally well at ${places}. Say which with --surah.` });
  }
  let surah = 0;
  for (const block of blocks) {
    // A silence already explained by a note above needs no line of its own.
    const from = block.start - block.gapBefore;
    if (block.gapBefore && !notes.some((n) => n.to > from && n.from < block.start))
      rows.push({ kind: "note", key: `g${block.key}`, at: from, tone: "gap", text: `${block.gapBefore.toFixed(1)} s with no Quran found` });
    const opens = block.surah !== surah && !block.repeat ? block.surah : 0;
    surah = block.surah;
    rows.push({ kind: "ayah", key: block.key, at: block.start, block, opens });
  }
  return rows.sort((a, b) => a.at - b.at);
}

/** How far apart the engine and a reference put one word: the engine's time less theirs, in seconds. */
export type Apart = { word: number; start: number; end: number };

export function apartOf(words: Word[], reference: Reference | undefined): Apart[] {
  const out: Apart[] = [];
  reference?.words.forEach((theirs, i) => {
    if (theirs && words[i]) out.push({ word: i, start: words[i].start - theirs[0], end: words[i].end - theirs[1] });
  });
  return out;
}

/** The middle one of the sizes of some differences, and the share of them no larger than each limit. */
export function agreement(apart: number[], limits: number[]): { median: number; within: number[] } {
  const sizes = apart.map(Math.abs).sort((a, b) => a - b);
  if (!sizes.length) return { median: 0, within: limits.map(() => 0) };
  return { median: sizes[sizes.length >> 1], within: limits.map((limit) => sizes.filter((s) => s <= limit).length / sizes.length) };
}

/** A reference's words in the order they begin, to find the one it has sounding at a moment. */
export type Theirs = { starts: Float64Array; ends: Float64Array; words: Int32Array };

export function theirsOf(reference: Reference): Theirs {
  const rows = reference.words.flatMap((span, i) => (span ? [[span[0], span[1], i]] : [])).sort((a, b) => a[0] - b[0]);
  return { starts: Float64Array.from(rows, (r) => r[0]), ends: Float64Array.from(rows, (r) => r[1]), words: Int32Array.from(rows, (r) => r[2]) };
}

/** The word a reference has sounding at `time`, as an index into the recording's words, or -1. */
export function theirWordAt(theirs: Theirs, time: number): number {
  let lo = 0;
  let hi = theirs.starts.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (theirs.starts[mid] <= time) lo = mid + 1;
    else hi = mid;
  }
  return lo > 0 && theirs.ends[lo - 1] > time ? theirs.words[lo - 1] : -1;
}

/** The word being spoken at `time`, or -1 in a pause. */
export function wordAt(words: Word[], time: number): number {
  let lo = 0;
  let hi = words.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (words[mid].end <= time) lo = mid + 1;
    else if (words[mid].start > time) hi = mid - 1;
    else return mid;
  }
  return -1;
}

/** The last word to have begun by `time`: the one being spoken, or the one before a pause. */
export function lastAt(words: Word[], time: number): number {
  let lo = 0;
  let hi = words.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (words[mid].start <= time) lo = mid + 1;
    else hi = mid;
  }
  return Math.max(lo - 1, 0);
}

/** A line of sound: a few seconds of recitation drawn to scale, as one line of text. */
export type Line = { from: number; to: number; first: number; last: number };

const LEAD_S = 0.25; // sound shown before a line's first word and after its last

/** Cut the recitation into lines of about `span` seconds. A line ends at a pause where it can,
 *  and always at a long silence and where the reciter went back. */
export function linesOf(words: Word[], span: number): Line[] {
  const room = span - 2 * LEAD_S;
  const lines: Line[] = [];
  let first = 0;
  while (first < words.length) {
    const length = (k: number) => words[k].end - words[first].start;
    const breaks = (k: number) => words[k + 1].start - words[k].end >= GAP_S || words[k + 1].repeat;
    let last = first;
    while (last + 1 < words.length && length(last + 1) <= room && !breaks(last)) last++;
    if (last + 1 < words.length && !breaks(last) && words[last + 1].start - words[last].end < 0.15) {
      // It would end in the middle of a breath: end it at the last pause in its second half.
      for (let k = last - 1; k >= first && length(k) >= room / 2; k--) {
        if (words[k + 1].start - words[k].end >= 0.15) {
          last = k;
          break;
        }
      }
    }
    const from = words[first].start - LEAD_S;
    lines.push({ from, to: from + Math.max(span, length(last) + 2 * LEAD_S), first, last });
    first = last + 1;
  }
  return lines;
}

/** The line to show at `time`: the one being recited, or after it has run out, the next. */
export function lineAt(lines: Line[], time: number): number {
  let lo = 0;
  let hi = lines.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (lines[mid].from <= time) lo = mid + 1;
    else hi = mid;
  }
  const at = Math.max(lo - 1, 0);
  return lines[at] && time > lines[at].to && at + 1 < lines.length ? at + 1 : at;
}

/** Something a person may want to listen to: the engine was unsure, or the reciter did
 *  something other than read straight on. */
export type Check = {
  at: number;
  kind: "went back" | "unsure" | "not heard" | "no Quran" | "undecided" | "not Quran";
  text: string;
  detail: string;
};

export function checksOf(recording: Recording, blocks: Block[]): Check[] {
  const words = recording.words;
  const out: Check[] = [];
  words.forEach((w, i) => {
    if (w.repeat) out.push({ at: w.start, kind: "went back", text: `to ${refOf(w)}`, detail: i ? `after ${refOf(words[i - 1])}` : "" });
  });
  // Unsure words that follow one another are one thing to listen to, not several.
  for (let i = 0; i < words.length; i++) {
    if (!unsure(words[i])) continue;
    let j = i;
    while (j + 1 < words.length && unsure(words[j + 1]) && words[j + 1].start - words[j].end < PAUSE_S) j++;
    const lowest = Math.min(...words.slice(i, j + 1).map((w) => w.confidence));
    out.push({
      at: words[i].start,
      kind: "unsure",
      text: j > i ? `${j - i + 1} words from ${refOf(words[i])}` : refOf(words[i]),
      detail: `confidence ${lowest.toFixed(2)}`,
    });
    i = j;
  }
  for (const block of blocks) {
    if (block.missing) out.push({ at: block.start, kind: "not heard", text: `${block.surah}:${block.ayah} ${block.missing}`, detail: "" });
    if (block.gapBefore) out.push({ at: block.start - block.gapBefore, kind: "no Quran", text: `${block.gapBefore.toFixed(1)} s`, detail: `before ${block.surah}:${block.ayah}` });
  }
  for (const [from, to] of recording.formulas ?? []) out.push({ at: from, kind: "not Quran", text: "isti'adha or closing formula", detail: `${(to - from).toFixed(1)} s` });
  for (const piece of recording.pieces) {
    if (!piece.words && piece.could_be?.length) out.push({ at: piece.start, kind: "undecided", text: `fits ${piece.could_be.length} places`, detail: `${(piece.end - piece.start).toFixed(1)} s` });
  }
  return out.sort((a, b) => a.at - b.at);
}

export type Stats = {
  words: number;
  ayahs: number;
  surahs: string;
  reciting: number; // seconds
  rate: number; // words a minute while reciting
  repeats: number;
  unsure: number;
  fine: number; // share of words timed sound by sound
};

export function statsOf(recording: Recording, blocks: Block[]): Stats {
  const quran = recording.words.filter((w) => w.word > 0);
  const reciting = blocks.reduce((sum, b) => sum + b.end - b.start, 0);
  const surahs = [...new Set(quran.map((w) => w.surah))];
  const ayahs = new Set(quran.map((w) => `${w.surah}:${w.ayah}`));
  let where = "";
  if (surahs.length === 1) {
    const numbers = quran.map((w) => w.ayah);
    const [low, high] = [Math.min(...numbers), Math.max(...numbers)];
    where = `${surahName(surahs[0])} ${low === high ? low : `${low}–${high}`}`;
  } else if (surahs.length) where = surahs.length <= 4 ? surahs.map(surahName).join(", ") : `${surahs.length} surahs`;
  return {
    words: quran.length,
    ayahs: ayahs.size,
    surahs: where,
    reciting,
    rate: reciting ? Math.round(quran.length / (reciting / 60)) : 0,
    repeats: quran.filter((w) => w.repeat).length,
    unsure: quran.filter(unsure).length,
    fine: quran.length ? quran.filter((w) => w.fine).length / quran.length : 0,
  };
}

/** How this reciter keeps each rule: how many letters it is on, how long they usually held
 *  it (in counts), and how many were held for under half of that or over twice it. */
export type Kept = { rule: Rule; letters: number; held: number | null; wanted: string | undefined; short: number; long: number };

export function keptOf(recording: Recording): Kept[] {
  const letters = new Map<Rule, number>();
  const held = new Map<Rule, number[]>();
  for (const word of recording.words) {
    for (const part of word.parts) {
      if (!part.rule) continue;
      letters.set(part.rule, (letters.get(part.rule) ?? 0) + 1);
      if (part.held && recording.count_s) held.set(part.rule, [...(held.get(part.rule) ?? []), part.held / recording.count_s]);
    }
  }
  // The engine's own usual length is the better one: it knows a sound two words share as one.
  const usual = recording.judged?.usual ?? {};
  const off = recording.judged?.off ?? [];
  return (Object.keys(RULES) as Rule[])
    .filter((rule) => letters.has(rule))
    .map((rule) => ({
      rule,
      letters: letters.get(rule)!,
      held: usual[rule] && recording.count_s ? usual[rule].seconds / recording.count_s : median(held.get(rule) ?? []),
      wanted: countsFor(rule),
      short: off.filter((o) => o.rule === rule && o.verdict === "short").length,
      long: off.filter((o) => o.rule === rule && o.verdict === "long").length,
    }));
}
