export type Word = {
  surah: number;
  ayah: number;
  word: number; // 1-based position in the ayah; 0 for a basmala that opens a surah
  start: number;
  end: number;
  repeat: boolean; // the reciter went back and this word begins the re-reading
  confidence: number;
  text: string;
  cuts: number[]; // where each letter starts in `text`
  letters: number[]; // when each letter starts, in seconds; empty if unknown
  rules: (Rule | null)[]; // the tajweed rule on each letter, as it held where the reciter stopped and read on
  written?: (Rule | null)[]; // the rules as the text marks them, where those differ
  fine?: boolean; // timed sound by sound by the phone-level aligner
  held?: (number | null)[]; // how long each letter's held sound (long vowel, nasal) lasted
  sound?: ("vowel" | "nasal" | null)[]; // which of the two it was
  coarse?: [number, number]; // the word's start and end before refinement
  parts: Part[]; // the three lists above, joined, for drawing
};

/** One letter as a reader sees it: a base letter with the marks written on it. */
export type Part = {
  text: string;
  start: number | null;
  end: number;
  rule: Rule | null;
  held: number | null;
  sound: "vowel" | "nasal" | null;
};

export const RULES = {
  madd_2: { group: "madd2", name: "natural madd, 2 counts", counts: "2" },
  madd_246: { group: "madd246", name: "madd before a stop, 2, 4 or 6 counts", counts: "2, 4 or 6" },
  madd_munfasil: { group: "madd45", name: "separated madd, 4 to 5 counts", counts: "4 to 5" },
  madd_muttasil: { group: "madd45", name: "connected madd, 4 to 5 counts", counts: "4 to 5" },
  madd_6: { group: "madd6", name: "necessary madd, 6 counts", counts: "6" },
  ghunnah: { group: "ghunnah", name: "ghunnah, nasal sound held 2 counts", counts: "2" },
  ikhfa: { group: "ikhfa", name: "ikhfa, noon hidden in the next letter", counts: "2" },
  ikhfa_shafawi: { group: "ikhfa", name: "ikhfa of meem before ba", counts: "2" },
  iqlab: { group: "ikhfa", name: "iqlab, noon turned to meem before ba", counts: "2" },
  idghaam_ghunnah: { group: "idgham", name: "idgham with ghunnah, noon merged into the next letter", counts: "2" },
  idghaam_shafawi: { group: "idgham", name: "idgham of meem into meem", counts: "2" },
  idghaam_no_ghunnah: { group: "merge", name: "idgham without ghunnah, noon merged into lam or ra" },
  idghaam_mutajanisayn: { group: "merge", name: "idgham of two letters from one place of articulation" },
  idghaam_mutaqaribayn: { group: "merge", name: "idgham of two letters from nearby places of articulation" },
  qalqalah: { group: "qalqalah", name: "qalqalah, the letter bounces" },
  hamzat_wasl: { group: "silent", name: "hamzat wasl, silent when joined to the word before" },
  lam_shamsiyyah: { group: "silent", name: "lam before a sun letter, not sounded" },
  silent: { group: "silent", name: "written but not sounded" },
} as const satisfies Record<string, { group: string; name: string; counts?: string }>;
export type Rule = keyof typeof RULES;
export const countsFor = (rule: Rule): string | undefined => (RULES[rule] as { counts?: string }).counts;

/** A sound that two words recited without a pause share: a noon merged into the next word's
 *  first letter or hidden before it, a long vowel drawn out before a hamza. */
export type Join = {
  words: [number, number]; // the two words, as indices into `words`
  rule: Rule;
  from: number[]; // the letters of the first word that take part
  into: number[]; // and of the second
  start: number;
  end: number;
  sound: "nasal" | "vowel" | null; // what is held, if anything is
  fine: boolean; // heard by the phone-level aligner; otherwise the time is a rough one
};

export type Recording = {
  name: string;
  title?: string | null;
  seconds: number;
  took: number;
  made: string;
  // What the caller said the recording is from, if anything.
  hint?: { surah: number; ayahs: [number, number] | null } | null;
  // `could_be`: for a piece given no words, the places its letters fit equally well.
  pieces: { start: number; end: number; words: number; could_be?: [string, string][] }[];
  formulas?: [number, number][]; // where an isti'adha or a closing formula was said
  count_s?: number | null; // seconds per count for this reciter, from their natural madds
  words: Word[];
  joins?: Join[];
  stops?: Stop[];
  passed?: { word: number; at: number; sign: "ayah end" | "must stop" | "saktah" }[];
  judged?: { usual: Partial<Record<Rule, { seconds: number; sounds: number }>>; off: Off[] };
  reference?: Reference;
};

/** A reciter's recordings taken together against someone else's timings of them
 *  (tools/reference_qurancom.py show). Times are seconds of a recording; gaps are milliseconds. */
export type Overview = {
  name: string;
  title: string;
  source: string;
  // The engine's start of a word less theirs, counted in steps: `counts[i]` from `from + i * step`.
  apart: { from: number; step: number; counts: number[]; beyond: number; words: number; median: number };
  // The middle gap in each five minutes of the longest recordings, as [minute, gap].
  drift: { surah: number; points: [number, number][] }[];
  surahs: { surah: number; name: string; minutes: number; words: number; median: number | null; within: number | null }[];
  figures: [what: string, compared: number, median: number, within100: number, over300: number][];
  // A stretch of sound: its loudness as a digit for every `step` seconds, and its words as both time them.
  examples: {
    surah: number;
    from: number;
    to: number;
    step: number;
    level: string;
    words: { ref: string; text: string; ours: [number, number]; theirs: [number, number] | null }[];
  }[];
  // The share of ayah ends within each distance of where the sound stops, where that was measured.
  ends?: { limits: number[]; ayahs: number; ours: number[]; theirs: number[] };
};

/** Someone else's timings of the same recording, word for word (tools/reference_qurancom.py). */
export type Reference = {
  source: string; // whose they are: "quran.com"
  from: string; // where they were fetched from
  words: ([start: number, end: number] | null)[]; // for each of `words`; null where they have none
};

/** A place where the reciter stopped. */
export type Stop = {
  word: number; // the word stopped on
  start: number;
  end: number | null; // when the reciter began again; null at the end of the recording
  where: "ayah end" | "inside";
  sign: string | null; // the stopping sign written after the word: "may stop", "better to go on", ...
  then: "went on" | "went back" | "went elsewhere" | "ended";
};

/** A held sound far from this reciter's usual length for its rule. */
export type Off = {
  word: number;
  letter?: number;
  join?: number;
  rule: Rule;
  held: number;
  usual: number;
  verdict: "short" | "long";
};

export type Summary = {
  name: string;
  title: string | null;
  seconds: number;
  made: string;
  words: number;
  first: string;
  last: string;
};

async function get<T>(url: string): Promise<T> {
  const response = await fetch(url, { cache: "no-store" });
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return response.json();
}

// Built with VITE_TAWQIT_STATIC set, the page is a site of its own: the results are files beside
// it (tools/demo_static.py writes them) and each recording plays from where it is published.
export const STATIC = !!import.meta.env.VITE_TAWQIT_STATIC;
const DATA = `${import.meta.env.BASE_URL}data`;
const published = new Map<string, string>();

export async function fetchRecordings(): Promise<Summary[]> {
  if (!STATIC) return get<Summary[]>("/api/recordings");
  const list = await get<(Summary & { audio: string })[]>(`${DATA}/recordings.json`);
  for (const r of list) published.set(r.name, r.audio);
  return list;
}
// The mushaf typeface was drawn for its publisher's own spelling of the text, which writes the
// "open" tanween (fathatan, dammatan, kasratan with the strokes staggered) at other code points
// than ours. Without this the font has no shape for them and leaves a hole. The text is not
// otherwise normalised: composing it would produce an alef-with-madda the font also lacks.
const OPEN_TANWEEN: Record<string, string> = { "\u08F0": "\u0657", "\u08F1": "\u065E", "\u08F2": "\u0656", "\u200F": "" };
const forMushafFont = (text: string) => text.replace(/[\u08F0-\u08F2\u200F]/g, (c) => OPEN_TANWEEN[c]);

export const fetchOverviews = async () =>
  STATIC ? [] : get<{ name: string; title: string; source: string; recordings: number }[]>("/api/overviews");
export const fetchOverview = (name: string) => get<Overview>(`/api/overviews/${encodeURIComponent(name)}`);

export async function fetchRecording(name: string): Promise<Recording> {
  const recording = await get<Recording>(STATIC ? `${DATA}/recordings/${encodeURIComponent(name)}.json` : `/api/recordings/${encodeURIComponent(name)}`);
  for (const word of recording.words) {
    const cuts = word.cuts?.length ? word.cuts : [0];
    word.parts = cuts.map((from, k) => ({
      text: forMushafFont(word.text.slice(from, cuts[k + 1])),
      start: word.letters?.[k] ?? null,
      end: word.letters?.[k + 1] ?? word.end,
      rule: word.rules?.[k] ?? null,
      held: word.held?.[k] ?? null,
      sound: word.sound?.[k] ?? null,
    }));
    word.text = forMushafFont(word.text);
  }
  return recording;
}
export const audioUrl = (name: string) => (STATIC ? (published.get(name) ?? "") : `/api/audio/${encodeURIComponent(name)}`);

const SURAHS = [
  "al-Fatihah", "al-Baqarah", "Al Imran", "an-Nisa", "al-Ma'idah", "al-An'am", "al-A'raf", "al-Anfal", "at-Tawbah", "Yunus",
  "Hud", "Yusuf", "ar-Ra'd", "Ibrahim", "al-Hijr", "an-Nahl", "al-Isra", "al-Kahf", "Maryam", "Ta-Ha",
  "al-Anbiya", "al-Hajj", "al-Mu'minun", "an-Nur", "al-Furqan", "ash-Shu'ara", "an-Naml", "al-Qasas", "al-Ankabut", "ar-Rum",
  "Luqman", "as-Sajdah", "al-Ahzab", "Saba", "Fatir", "Ya-Sin", "as-Saffat", "Sad", "az-Zumar", "Ghafir",
  "Fussilat", "ash-Shura", "az-Zukhruf", "ad-Dukhan", "al-Jathiyah", "al-Ahqaf", "Muhammad", "al-Fath", "al-Hujurat", "Qaf",
  "adh-Dhariyat", "at-Tur", "an-Najm", "al-Qamar", "ar-Rahman", "al-Waqi'ah", "al-Hadid", "al-Mujadilah", "al-Hashr", "al-Mumtahanah",
  "as-Saff", "al-Jumu'ah", "al-Munafiqun", "at-Taghabun", "at-Talaq", "at-Tahrim", "al-Mulk", "al-Qalam", "al-Haqqah", "al-Ma'arij",
  "Nuh", "al-Jinn", "al-Muzzammil", "al-Muddaththir", "al-Qiyamah", "al-Insan", "al-Mursalat", "an-Naba", "an-Nazi'at", "Abasa",
  "at-Takwir", "al-Infitar", "al-Mutaffifin", "al-Inshiqaq", "al-Buruj", "at-Tariq", "al-A'la", "al-Ghashiyah", "al-Fajr", "al-Balad",
  "ash-Shams", "al-Layl", "ad-Duha", "ash-Sharh", "at-Tin", "al-Alaq", "al-Qadr", "al-Bayyinah", "az-Zalzalah", "al-Adiyat",
  "al-Qari'ah", "at-Takathur", "al-Asr", "al-Humazah", "al-Fil", "Quraysh", "al-Ma'un", "al-Kawthar", "al-Kafirun", "an-Nasr",
  "al-Masad", "al-Ikhlas", "al-Falaq", "an-Nas",
]; // prettier-ignore
export const surahName = (surah: number) => SURAHS[surah - 1] ?? `surah ${surah}`;

/** "al-Kahf 1–110" for a stretch given as "18:1" and "18:110". */
export function rangeOf(first: string, last: string): string {
  if (!first) return "no Quran found";
  const [s1, a1] = first.split(":").map(Number);
  const [s2, a2] = last.split(":").map(Number);
  if (s1 !== s2) return `${surahName(s1)} ${a1} – ${surahName(s2)} ${a2}`;
  return `${surahName(s1)} ${a1 === a2 ? a1 : `${a1}–${a2}`}`;
}

/** Where recordings come from, read off the folder each file was in. */
const KINDS: [prefix: string, label: string][] = [
  ["qurancom_", "From quran.com"],
  ["user_", "Yours"],
  ["youtube_", "From YouTube"],
  ["clips_", "Learners"],
];
export const kindOf = (name: string) => KINDS.find(([prefix]) => name.startsWith(prefix))?.[1] ?? "Reciters";

/** A name to show for a recording that was given no title: its file name, tidied. */
export function pretty(name: string): string {
  const prefix = KINDS.find(([p]) => name.startsWith(p))?.[0] ?? "";
  const bare = name.slice(prefix.length).replace(/_\d{3}$/, "").replace(/[_-]+/g, " ").trim();
  return bare.charAt(0).toUpperCase() + bare.slice(1);
}

export function clock(seconds: number): string {
  const s = Math.max(seconds, 0);
  return `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;
}
