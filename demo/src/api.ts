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
  rules: (Rule | null)[]; // the tajweed rule on each letter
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

export const LEGEND: { group: string; label: string }[] = [
  { group: "madd2", label: "madd 2" },
  { group: "madd246", label: "madd 2/4/6" },
  { group: "madd45", label: "madd 4–5" },
  { group: "madd6", label: "madd 6" },
  { group: "ghunnah", label: "ghunnah" },
  { group: "ikhfa", label: "ikhfa, iqlab" },
  { group: "idgham", label: "idgham with ghunnah" },
  { group: "merge", label: "idgham without" },
  { group: "qalqalah", label: "qalqalah" },
  { group: "silent", label: "not sounded" },
];

export type Recording = {
  name: string;
  seconds: number;
  took: number;
  made: string;
  pieces: { start: number; end: number; words: number }[];
  count_s?: number | null; // seconds per count for this reciter, from their natural madds
  words: Word[];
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

export const fetchRecordings = () => get<Summary[]>("/api/recordings");
// The mushaf typeface was drawn for its publisher's own spelling of the text, which writes the
// "open" tanween (fathatan, dammatan, kasratan with the strokes staggered) at other code points
// than ours. Without this the font has no shape for them and leaves a hole. The text is not
// otherwise normalised: composing it would produce an alef-with-madda the font also lacks.
const OPEN_TANWEEN: Record<string, string> = { "\u08F0": "\u0657", "\u08F1": "\u065E", "\u08F2": "\u0656", "\u200F": "" };
const forMushafFont = (text: string) => text.replace(/[\u08F0-\u08F2\u200F]/g, (c) => OPEN_TANWEEN[c]);

export async function fetchRecording(name: string): Promise<Recording> {
  const recording = await get<Recording>(`/api/recordings/${encodeURIComponent(name)}`);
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
export const audioUrl = (name: string) => `/api/audio/${encodeURIComponent(name)}`;

export function clock(seconds: number): string {
  const s = Math.max(seconds, 0);
  return `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;
}
