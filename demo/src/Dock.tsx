import { createEffect, createMemo, createSignal, For, onSettled, Show } from "solid-js";
import { audioUrl, clock, countsFor, type Join, RULES, type Word, type Reference } from "./api";
import { type Block, type Line, ms, refOf, unsure } from "./model";

/** What stays at the foot of the window while the text scrolls: the line being recited drawn
 *  to scale, what is sounding now, and the controls. */

const RATE = 16000; // what the engine itself hears

// The audio is decoded whole, once: to draw its sound. One recording is kept at a time.
let context: AudioContext | undefined;
const decoded = new Map<string, Promise<AudioBuffer>>();
function bufferOf(name: string): Promise<AudioBuffer> {
  let made = decoded.get(name);
  if (!made) {
    context ??= new AudioContext({ sampleRate: RATE });
    const decoder = context;
    made = (async () => {
      const response = await fetch(audioUrl(name));
      if (!response.ok) throw new Error(`audio: ${response.status}`);
      return decoder.decodeAudioData(await response.arrayBuffer());
    })();
    decoded.clear();
    decoded.set(name, made);
  }
  return made;
}

/** The letter sounding now, or the sound two words share, with when it began and ends. */
export type Sounding = { word: number; letter: number; join: Join | null; from: number; to: number };

/** The recording's samples once they are decoded, and null until then. Decoding the whole
 *  recording takes memory, so it is done only when `wanted`. */
export function useSamples(name: () => string, wanted: () => boolean) {
  const [got, setGot] = createSignal<{ name: string; data: Float32Array } | null>(null);
  createEffect(
    () => [name(), wanted()] as const,
    ([which, on]) => {
      if (!on) return;
      let live = true;
      bufferOf(which).then(
        (buffer) => live && setGot({ name: which, data: buffer.getChannelData(0) }),
        () => {},
      );
      return () => {
        live = false;
      };
    },
  );
  return () => {
    const have = got();
    return have && have.name === name() && wanted() ? have.data : null;
  };
}

/** The loudest sample in each of `count` equal slices of `from`..`to` seconds. */
function peaksOf(samples: Float32Array, from: number, to: number, count: number): Float32Array {
  const out = new Float32Array(count);
  const each = ((to - from) * RATE) / count;
  const stride = Math.max(1, Math.floor(each / 300)); // a few hundred samples say how loud a slice is
  for (let b = 0; b < count; b++) {
    const end = Math.min(Math.floor(from * RATE + (b + 1) * each), samples.length);
    for (let i = Math.max(Math.floor(from * RATE + b * each), 0); i < end; i += stride) {
      const level = Math.abs(samples[i]);
      if (level > out[b]) out[b] = level;
    }
  }
  return out;
}

const BAR = 3; // the width of one bar of sound and of the space after it, in pixels
const GAP = 2;

/** Follows the width of an element. */
function useWidth(element: () => HTMLElement) {
  const [width, setWidth] = createSignal(0);
  onSettled(() => {
    const watcher = new ResizeObserver(() => setWidth(element().clientWidth));
    watcher.observe(element());
    return () => watcher.disconnect();
  });
  return width;
}

/** A letter by itself, in the shape it has inside its word. */
function shaped(text: string, at: number, of: number): string {
  const joiner = "‍";
  return `${at ? joiner : ""}${text}${at + 1 < of ? joiner : ""}`;
}

/** A difference in time with its sign: "+35 ms" is later. */
export const signed = (seconds: number) => `${seconds >= 0 ? "+" : "−"}${Math.abs(Math.round(seconds * 1000))} ms`;

/** A few seconds of the recitation as one line, read right to left like the text: each word
 *  as wide as it lasted, its letters under it, a bar under two words for a sound they share,
 *  and the sound itself beneath. Where the recording has someone else's timings too, their words
 *  are drawn as brackets under the letters. */
export function Lane(props: {
  line: Line | undefined;
  words: Word[];
  joins: Join[];
  time: number;
  current: number;
  sounding: Sounding | null;
  samples: Float32Array | null;
  tajweed: boolean;
  other?: Reference; // someone else's timings of the same words, given a line of their own
  otherNow?: number; // the word those have sounding now
  onSeek: (time: number) => void;
}) {
  let lane!: HTMLDivElement;
  const width = useWidth(() => lane);
  const from = () => props.line?.from ?? 0;
  const length = () => (props.line ? props.line.to - props.line.from : 1);
  const share = (seconds: number) => `${(seconds / length()) * 100}%`;
  const box = (start: number, end: number) => ({ right: share(start - from()), width: share(end - start) });
  const pixels = (seconds: number) => (seconds / length()) * width();

  // Everything that sounds inside the line's stretch of time, which can run past its last word.
  const shown = createMemo(() => {
    const line = props.line;
    if (!line) return [];
    const out: number[] = [];
    for (let i = line.first; i < props.words.length && props.words[i].start < line.to; i++) out.push(i);
    return out;
  });
  // The other timings' words in the same stretch: they can be a second and more from the engine's.
  const theirs = createMemo(() => {
    const line = props.line;
    const spans = props.other?.words;
    if (!line || !spans) return [];
    const out: number[] = [];
    for (let i = Math.max(line.first - 20, 0); i < props.words.length && props.words[i].start < line.to + 4; i++) {
      const span = spans[i];
      if (span && span[1] > line.from && span[0] < line.to) out.push(i);
    }
    return out;
  });
  const ties = createMemo(() => {
    const line = props.line;
    return line ? props.joins.filter((j) => j.end > line.from && j.start < line.to && j.end > j.start) : [];
  });

  // The sound as bars, used as a mask so that the part already heard can take another colour.
  const mask = createMemo(() => {
    const line = props.line;
    const count = Math.floor(width() / (BAR + GAP));
    if (!line || !props.samples || count < 2) return "";
    const peaks = peaksOf(props.samples, line.from, line.to, count);
    const top = Math.max(...peaks, 1e-4);
    const canvas = document.createElement("canvas");
    canvas.width = count * (BAR + GAP);
    canvas.height = 64;
    const g = canvas.getContext("2d")!;
    for (let b = 0; b < count; b++) {
      const tall = Math.max(Math.sqrt(peaks[b] / top) * canvas.height, 2); // the root, so quiet sounds still show
      g.fillRect(canvas.width - (b + 1) * (BAR + GAP), canvas.height - tall, BAR, tall); // time runs right to left
    }
    return `url(${canvas.toDataURL()})`;
  });
  const heard = () => Math.min(Math.max((props.time - from()) / length(), 0), 1);
  const seconds = createMemo(() => {
    const line = props.line;
    const out: number[] = [];
    for (let t = line ? Math.ceil(line.from) : 0; line && t < line.to; t++) if (t >= 0) out.push(t);
    return out;
  });

  return (
    <div
      class={["lane", { tajweed: props.tajweed, compared: !!props.other }]}
      ref={(el) => (lane = el)}
      onClick={(e) => {
        const area = lane.getBoundingClientRect();
        props.onSeek(Math.max(from() + ((area.right - e.clientX) / area.width) * length(), 0));
      }}
    >
      <Show when={props.line} fallback={<span class="lane-note">no Quran to show</span>}>
        <div class="lane-sound" style={{ "mask-image": mask(), "-webkit-mask-image": mask(), "--heard": `${heard() * 100}%` }} />
        <For each={shown()} keyed={(i) => i}>
          {(i) => (
            <span
              class={["lane-word", { now: i() === props.current, unsure: unsure(props.words[i()]), repeat: props.words[i()].repeat }]}
              dir="rtl"
              style={box(props.words[i()].start, props.words[i()].end)}
            >
              {props.words[i()].text}
            </span>
          )}
        </For>
        <For each={shown()} keyed={(i) => i}>
          {(i) => (
            <For each={props.words[i()].parts} keyed={false}>
              {(part, k) => (
                <Show when={part().start !== null && part().end > part().start!}>
                  <span
                    class={[
                      "lane-letter",
                      part().rule ? `t-${RULES[part().rule!].group}` : undefined,
                      { on: !props.sounding?.join && props.sounding?.word === i() && props.sounding?.letter === k },
                    ]}
                    dir="rtl"
                    style={box(part().start!, part().end)}
                    title={`${ms(part().end - part().start!)}${part().rule ? ` · ${RULES[part().rule!].name}` : ""}`}
                  >
                    {pixels(part().end - part().start!) >= 15 ? shaped(part().text, k, props.words[i()].parts.length) : ""}
                  </span>
                </Show>
              )}
            </For>
          )}
        </For>
        <Show when={props.other}>
          {(other) => (
            <>
              <For each={theirs()} keyed={(i) => i}>
                {(i) => (
                  <span
                    class={["lane-other", { now: i() === props.otherNow }]}
                    dir="rtl"
                    style={box(other().words[i()]![0], other().words[i()]![1])}
                    title={`${other().source}: ${refOf(props.words[i()])} at ${other().words[i()]![0].toFixed(2)}–${other().words[i()]![1].toFixed(2)} s · its start is ${signed(other().words[i()]![0] - props.words[i()].start)} from the engine's, its end ${signed(other().words[i()]![1] - props.words[i()].end)}`}
                  >
                    {props.words[i()].text}
                  </span>
                )}
              </For>
              <span class="lane-tag ours">tawqit</span>
              <span class="lane-tag theirs">{other().source}</span>
            </>
          )}
        </Show>
        <For each={ties()}>
          {(join) => (
            <span
              class={["lane-tie", `t-${RULES[join.rule].group}`, { on: props.sounding?.join === join, rough: !join.fine }]}
              style={box(join.start, join.end)}
              title={`${RULES[join.rule].name} · shared by two words · ${ms(join.end - join.start)}${join.fine ? "" : " (roughly)"}`}
            />
          )}
        </For>
        <For each={seconds()}>
          {(t) => (
            <span class="lane-second" style={{ right: share(t - from()) }}>
              {clock(t).slice(0, -2)}
            </span>
          )}
        </For>
        <Show when={props.time >= from() && props.time <= from() + length()}>
          <span class="lane-head" style={{ right: share(props.time - from()) }} />
        </Show>
      </Show>
    </div>
  );
}

/** One line of words about what is sounding now. It keeps its height whatever it says. */
export function Readout(props: {
  other?: Reference; // someone else's timings of the same words
  otherNow?: number; // the word those have sounding now
  words: Word[];
  time: number;
  current: number;
  sounding: Sounding | null;
  through: number;
  unit: number | null | undefined; // seconds in one count, for this reciter
  line: Line | undefined;
  span: number;
  spans: number[];
  onSpan: (seconds: number) => void;
}) {
  const word = () => props.words[props.current];
  const theirs = () => {
    const i = props.otherNow ?? -1;
    const span = i < 0 ? null : props.other?.words[i];
    return span ? { word: props.words[i], span } : undefined;
  };
  const part = () => {
    const s = props.sounding;
    return s && !s.join ? props.words[s.word]?.parts[s.letter] : undefined;
  };
  const counts = (seconds: number) => (props.unit ? ` ≈ ${(seconds / props.unit).toFixed(1)} counts` : "");
  return (
    <div class="readout">
      <Show when={word()} fallback={<span class="muted">{clock(props.time)} · between words</span>}>
        {(w) => (
          <>
            <span class="ref">{refOf(w())}</span>
            <span class="ar" dir="rtl">
              {w().text}
            </span>
            <span class="muted">
              {w().start.toFixed(2)}–{w().end.toFixed(2)} s · {ms(w().end - w().start)} · confidence {w().confidence.toFixed(2)}
            </span>
          </>
        )}
      </Show>
      <Show when={props.other}>
        {(o) => (
          <span class="other" title={`What ${o().source} has sounding now, and how far its times for that word are from the engine's`}>
            <b>{o().source}</b>
            <Show when={theirs()} fallback={<span>between words</span>}>
              {(t) => (
                <>
                  <span>{refOf(t().word)}</span>
                  <span class="ar small" dir="rtl">
                    {t().word.text}
                  </span>
                  <span>
                    {t().span[0].toFixed(2)}–{t().span[1].toFixed(2)} s · start {signed(t().span[0] - t().word.start)} · end {signed(t().span[1] - t().word.end)}
                  </span>
                </>
              )}
            </Show>
          </span>
        )}
      </Show>
      <span class="sounding">
        <Show when={props.sounding?.join} keyed>
          {(join) => (
            <>
              <span class={["rule", `t-${RULES[join.rule].group}`]} title={RULES[join.rule].name}>
                {RULES[join.rule].name}
              </span>
              <span class="muted">shared by</span>
              <span class="ar small" dir="rtl">
                {props.words[join.words[0]].text} {props.words[join.words[1]].text}
              </span>
              <span class="meter">
                <i style={{ width: `${props.through * 100}%` }} />
              </span>
              <span>
                {ms(join.end - join.start)}
                {join.sound ? counts(join.end - join.start) : ""}
                {join.fine ? "" : " · roughly"}
              </span>
            </>
          )}
        </Show>
        <Show when={part()}>
          {(p) => (
            <>
              <Show when={p().rule} fallback={<span class="muted">{p().sound === "vowel" ? "long vowel" : ""}</span>}>
                {(rule) => (
                  <span class={["rule", `t-${RULES[rule()].group}`]} title={RULES[rule()].name}>
                    {RULES[rule()].name}
                  </span>
                )}
              </Show>
              <Show when={p().held}>
                {(held) => (
                  <>
                    <span class="meter">
                      <i style={{ width: `${props.through * 100}%` }} />
                    </span>
                    <span>
                      held {ms(held())}
                      {counts(held())}
                    </span>
                    <Show when={p().rule ? countsFor(p().rule!) : p().sound === "vowel" && "2"}>
                      {(wanted) => <span class="muted">rule: {wanted()}</span>}
                    </Show>
                  </>
                )}
              </Show>
            </>
          )}
        </Show>
      </span>
      <span class="zoom" title="How many seconds of sound the line above shows">
        <For each={props.spans}>
          {(seconds) => (
            <button class={{ on: props.span === seconds }} onClick={() => props.onSpan(seconds)}>
              {seconds} s
            </button>
          )}
        </For>
      </span>
    </div>
  );
}

/** The whole recording as bars of sound, coloured by what was found in it: an ayah, a place
 *  the reciter went back to, something that is not Quran. Click or drag to move through it. */
export function Scrubber(props: {
  seconds: number;
  time: number;
  blocks: Block[];
  formulas: [number, number][];
  doubts: number[]; // when each word the model was unsure of begins
  samples: Float32Array | null;
  onSeek: (time: number, play: boolean) => void;
}) {
  let canvas!: HTMLCanvasElement;
  let track!: HTMLDivElement;
  const width = useWidth(() => track);
  const [hover, setHover] = createSignal<number | null>(null);
  const [held, setHeld] = createSignal(false);
  const share = (seconds: number) => `${(seconds / props.seconds) * 100}%`;
  const timeAt = (clientX: number) => {
    const area = track.getBoundingClientRect();
    return Math.min(Math.max((clientX - area.left) / area.width, 0), 1) * props.seconds;
  };
  const blockAt = (time: number) => props.blocks.find((b) => b.start <= time && time <= b.end);
  const tip = createMemo(() => {
    const at = hover();
    if (at === null) return "";
    const block = blockAt(at);
    return `${clock(at)} · ${block ? `${block.basmala ? "basmala" : `${block.surah}:${block.ayah}`}${block.repeat ? " · went back" : ""}` : "no Quran"}`;
  });

  createEffect(
    () => [props.samples, width(), props.blocks, props.formulas, props.seconds] as const,
    ([samples, wide, blocks, formulas, seconds]) => {
      const scale = window.devicePixelRatio || 1;
      const count = Math.floor(wide / (BAR + GAP));
      if (count < 2) return;
      const height = canvas.clientHeight;
      canvas.width = Math.round(wide * scale);
      canvas.height = Math.round(height * scale);
      const g = canvas.getContext("2d")!;
      g.scale(scale, scale);
      const style = getComputedStyle(canvas);
      const colour = (name: string) => style.getPropertyValue(name).trim();
      const peaks = samples ? peaksOf(samples, 0, seconds, count) : null;
      const top = peaks ? Math.max(...peaks, 1e-4) : 1;
      let at = 0;
      for (let b = 0; b < count; b++) {
        const time = ((b + 0.5) / count) * seconds;
        while (at < blocks.length && blocks[at].end < time) at++;
        const block = at < blocks.length && blocks[at].start <= time ? blocks[at] : undefined;
        const formula = !block && formulas.some(([from, to]) => from <= time && time <= to);
        g.fillStyle = block ? colour(block.repeat ? "--warn" : block.basmala ? "--muted" : "--accent") : colour("--muted");
        g.globalAlpha = block ? (at % 2 || block.repeat ? 1 : 0.62) : formula ? 0.55 : 0.28;
        // Without the sound, a bar still says whether Quran was found there.
        const level = peaks ? Math.sqrt(peaks[b] / top) : block ? 0.6 : 0.15;
        const tall = Math.max(level * height, 2);
        g.beginPath();
        g.roundRect(b * (BAR + GAP), (height - tall) / 2, BAR, tall, BAR / 2);
        g.fill();
      }
    },
  );

  return (
    <div
      class="scrub"
      ref={(el) => (track = el)}
      onPointerDown={(e) => {
        setHeld(true);
        track.setPointerCapture(e.pointerId);
        props.onSeek(timeAt(e.clientX), false);
      }}
      onPointerMove={(e) => {
        setHover(timeAt(e.clientX));
        if (held()) props.onSeek(timeAt(e.clientX), false);
      }}
      onPointerUp={(e) => {
        if (held()) props.onSeek(timeAt(e.clientX), true);
        setHeld(false);
      }}
      onPointerCancel={() => setHeld(false)}
      onPointerLeave={() => setHover(null)}
    >
      <canvas ref={(el) => (canvas = el)} />
      <span class="scrub-ahead" style={{ left: share(props.time) }} />
      <For each={props.doubts}>{(at) => <span class="scrub-doubt" style={{ left: share(at) }} />}</For>
      <span class="scrub-head" style={{ left: share(props.time) }} />
      <Show when={hover() !== null}>
        <span class={["scrub-tip", { right: hover()! / props.seconds > 0.85, left: hover()! / props.seconds < 0.12 }]} style={{ left: share(hover()!) }}>
          {tip()}
        </span>
      </Show>
    </div>
  );
}

const RATES = [0.5, 0.75, 1, 1.25, 1.5];

export function Transport(props: {
  playing: boolean;
  time: number;
  seconds: number;
  rate: number;
  follow: boolean;
  onToggle: () => void;
  onStep: (by: number) => void;
  onRate: (rate: number) => void;
  onFollow: (on: boolean) => void;
  children: unknown; // the scrubber
}) {
  return (
    <div class="transport">
      <div class="buttons">
        <button title="The word before (←)" onClick={() => props.onStep(-1)}>
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d="M6 5h2v14H6zM20 5v14L9 12z" />
          </svg>
        </button>
        <button class="play" title={props.playing ? "Pause (space)" : "Play (space)"} onClick={props.onToggle}>
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d={props.playing ? "M7 5h4v14H7zM13 5h4v14h-4z" : "M8 5v14l11-7z"} />
          </svg>
        </button>
        <button title="The word after (→)" onClick={() => props.onStep(1)}>
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d="M16 5h2v14h-2zM4 5v14l11-7z" />
          </svg>
        </button>
      </div>
      <span class="clock">{clock(props.time)}</span>
      {props.children as never}
      <span class="clock muted">{clock(props.seconds)}</span>
      <button
        class="rate"
        title="How fast it plays. Click to change."
        onClick={() => props.onRate(RATES[(RATES.indexOf(props.rate) + 1) % RATES.length])}
      >
        {props.rate}×
      </button>
      <label class="switch" title="Keep the word being recited in view">
        <input type="checkbox" checked={props.follow} onChange={(e) => props.onFollow(e.currentTarget.checked)} /> follow
      </label>
    </div>
  );
}
