import { createEffect, createMemo, createSignal, For, onSettled, Show } from "solid-js";
import { audioUrl, clock, type Join, pretty, type Recording, type Rule, RULES, surahName, type Word } from "./api";
import { Lane, Readout, Scrubber, type Sounding, Transport, useSamples } from "./Dock";
import { apartOf, blocksOf, checksOf, keptOf, lastAt, lineAt, linesOf, ms, refOf, type Row, rowsOf, statsOf, tiesOf, theirsOf, theirWordAt, unsure, wordAt } from "./model";
import { Side, type Tab } from "./Side";

const SPANS = [5, 8, 12]; // seconds of sound the line can show
const LONG_S = 30 * 60; // a recording longer than this is not decoded until its sound is asked for

/** One recording: its text as it was recited, the line being recited drawn to scale, and
 *  lists of what is worth a look. The window never scrolls as a whole; each part has its own
 *  room, so nothing moves while a recitation plays except the text following it. */
export function Player(props: { recording: Recording; library: boolean; onLibrary: () => void }) {
  let audio!: HTMLAudioElement;
  let reader!: HTMLElement;
  // Back to the start whenever another recording is shown.
  const [time, setTime] = createSignal(() => (props.recording.name, 0));
  const [playing, setPlaying] = createSignal(false);
  const [rate, setRate] = createSignal(1);
  const [follow, setFollow] = createSignal(true);
  const [tajweed, setTajweed] = createSignal(true);
  const [span, setSpan] = createSignal(8);
  const [side, setSide] = createSignal(window.innerWidth >= 1180);
  const [tab, setTab] = createSignal<Tab>("joins");
  const [sound, setSound] = createSignal(() => props.recording.seconds <= LONG_S);

  // Whether someone else's timings of the recording are shown beside the engine's, where it has them.
  const [both, setBoth] = createSignal(() => (props.recording.name, false));

  const name = () => props.recording.name;
  const reference = () => props.recording.reference;
  const words = createMemo(() => props.recording.words);
  const joins = createMemo(() => props.recording.joins ?? []);
  const ties = createMemo(() => tiesOf(words(), joins()));
  const blocks = createMemo(() => blocksOf(words(), ties(), props.recording.stops ?? []));
  const apart = createMemo(() => apartOf(props.recording.words, reference()));
  const other = createMemo(() => (both() ? reference() : undefined));
  const theirs = createMemo(() => (other() ? theirsOf(other()!) : undefined));
  const rows = createMemo(() => rowsOf(props.recording, blocks()));
  const stats = createMemo(() => statsOf(props.recording, blocks()));
  const checks = createMemo(() => checksOf(props.recording, blocks()));
  const kept = createMemo(() => keptOf(props.recording));
  const doubts = createMemo(() => words().filter(unsure).map((w) => w.start));

  const current = createMemo(() => wordAt(words(), time()));
  // The word the other timings have sounding now: often not the engine's.
  const theirCurrent = createMemo(() => (theirs() ? theirWordAt(theirs()!, time()) : -1));
  const lines = createMemo(() => linesOf(words(), span()));
  const line = createMemo(() => lines()[lineAt(lines(), time())]);
  const samples = useSamples(name, sound);

  // What is sounding: a sound two words share, or failing that one letter of the word.
  const sounding = createMemo<Sounding | null>(
    () => {
      const index = current();
      if (index < 0) return null;
      const now = time();
      for (const k of [ties()[index], index ? ties()[index - 1] : -1]) {
        const join = k >= 0 ? joins()[k] : undefined;
        if (join && join.start <= now && now < join.end) return { word: index, letter: -1, join, from: join.start, to: join.end };
      }
      const parts = words()[index].parts;
      if (!parts.length || parts[0].start === null) return null;
      let k = 0;
      while (k + 1 < parts.length && parts[k + 1].start! <= now) k++;
      return { word: index, letter: k, join: null, from: parts[k].start!, to: parts[k].end };
    },
    { equals: (a, b) => a?.word === b?.word && a?.letter === b?.letter && a?.join === b?.join },
  );
  const through = createMemo(() => {
    const s = sounding();
    return s && s.to > s.from ? Math.min(Math.max((time() - s.from) / (s.to - s.from), 0), 1) : 0;
  });

  const seek = (to: number, play = true) => {
    // A millisecond in: the player can report a hair less than it was sent to, and sent to
    // the very start of a word it would then be in the pause before it.
    audio.currentTime = Math.max(to, 0) + 0.001;
    setTime(audio.currentTime);
    if (play) audio.play().catch(() => {});
  };
  const toggle = () => (audio.paused ? audio.play().catch(() => {}) : audio.pause());
  const step = (by: number) => {
    const list = words();
    const at = list.findIndex((w) => w.end > audio.currentTime);
    const target = list[Math.min(Math.max((at < 0 ? list.length : at) + by, 0), list.length - 1)];
    if (target) seek(target.start, !audio.paused);
  };
  /** Play from the next letter after now that a rule governs, going round to the first. */
  const nextWith = (rule: Rule) => {
    const list = words();
    const from = lastAt(list, time()) + 1;
    for (let n = 0; n < list.length; n++) {
      const word = list[(from + n) % list.length];
      const part = word.parts.find((p) => p.rule === rule);
      if (part) return seek(Math.max((part.start ?? word.start) - 0.4, word.start));
    }
  };

  onSettled(() => {
    // The audio element reports its position only a few times a second; ask on every frame.
    let frame = requestAnimationFrame(function tick() {
      if (!audio.paused) setTime(audio.currentTime);
      frame = requestAnimationFrame(tick);
    });
    const key = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLSelectElement || e.target instanceof HTMLInputElement) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.code === "Space") toggle();
      else if (e.code === "ArrowRight") step(1);
      else if (e.code === "ArrowLeft") step(-1);
      else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", key);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("keydown", key);
    };
  });

  // Mark what is sounding in the text by hand: thousands of letters are on the page and only a
  // few change. A letter fills as it is held, so a stretched sound can be seen stretching; a
  // sound two words share lights the letters of both, and the tie drawn between them.
  let lit: HTMLElement[] = [];
  createEffect(
    () => sounding(),
    (now) => {
      const ids = !now
        ? []
        : now.join
          ? [...now.join.from.map((k) => `l${now.join!.words[0]}_${k}`), ...now.join.into.map((k) => `l${now.join!.words[1]}_${k}`), `t${now.join.words[0]}`]
          : [`l${now.word}_${now.letter}`];
      lit = ids.map((id) => document.getElementById(id)).filter((el): el is HTMLElement => el !== null);
      for (const el of lit) el.classList.add("on");
      return () => {
        for (const el of lit) {
          el.classList.remove("on");
          el.style.removeProperty("--through");
        }
        lit = [];
      };
    },
  );
  createEffect(
    () => through(),
    (share) => {
      // The letters of a shared sound fill one after another, as one sound passing through them.
      const letters = lit.filter((el) => !el.classList.contains("tie"));
      letters.forEach((el, k) => {
        const part = Math.min(Math.max(share * letters.length - k, 0), 1);
        el.style.setProperty("--through", `${(part * 100).toFixed(1)}%`);
      });
    },
  );

  // The other timings' word is marked in the text as well, in their colour, beside the engine's.
  createEffect(
    () => theirCurrent(),
    (index) => {
      const el = index < 0 ? null : document.getElementById(`w${index}`);
      el?.classList.add("theirs");
      return () => el?.classList.remove("theirs");
    },
  );

  // The address is given to the player once it is on the page. Written into the markup, the
  // first recording shown failed to load in Chrome ("Media load rejected by URL safety check")
  // and did not play until another was chosen and it was chosen again.
  createEffect(
    () => audioUrl(name()),
    (url) => {
      audio.src = url;
      reader.scrollTop = 0;
    },
  );
  createEffect(
    () => rate(),
    (speed) => {
      audio.defaultPlaybackRate = speed; // what a recording chosen later starts at
      audio.playbackRate = speed;
    },
  );

  // Keep the word being spoken in view, a little above the middle of the text.
  createEffect(
    () => (follow() ? current() : -1),
    (index) => {
      const el = index < 0 ? null : document.getElementById(`w${index}`);
      if (!el) return;
      const box = el.getBoundingClientRect();
      const area = reader.getBoundingClientRect();
      if (box.top >= area.top + 48 && box.bottom <= area.bottom - 72) return;
      const by = box.top + box.height / 2 - (area.top + area.height * 0.4);
      // A few lines are scrolled through; a jump to another part of the recording is not.
      reader.scrollBy({ top: by, behavior: Math.abs(by) > area.height * 1.5 ? "instant" : "smooth" });
    },
  );

  const hint = createMemo(() => {
    const h = props.recording.hint;
    if (!h) return "";
    const [first, last] = h.ayahs ?? [];
    return `surah ${h.surah}${first ? `, ${first === last ? `ayah ${first}` : `ayahs ${first} to ${last}`}` : ""}`;
  });
  const title = () => (props.recording.title ?? pretty(name())).replace(/^(YouTube|Learner clip): /, "");
  const ayah = (row: Row) => (row.kind === "ayah" ? row : undefined);
  const tieTitle = (join: Join) =>
    `${RULES[join.rule].name}. One sound shared by the two words, ${ms(join.end - join.start)}${join.fine ? "" : " (roughly)"}`;
  const wordTitle = (w: Word) =>
    `${refOf(w)} · ${w.start.toFixed(2)}–${w.end.toFixed(2)} s · confidence ${w.confidence.toFixed(2)}${unsure(w) ? " · dotted line: the model was unsure this is the word recited" : ""}${w.fine ? "" : " · letters timed roughly"}`;

  return (
    <div class="work">
      <header class="head">
        <button class="icon" title={props.library ? "Hide the list of recordings" : "Show the list of recordings"} onClick={props.onLibrary}>
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d="M4 6h16v2H4zM4 11h16v2H4zM4 16h16v2H4z" />
          </svg>
        </button>
        <div class="title">
          <h2>{title()}</h2>
          <p>
            {stats().surahs || "no Quran found"} · {clock(props.recording.seconds)}
            <Show when={hint()}>
              <span title="The engine was told where to look and looked nowhere else"> · told: {hint()}</span>
            </Show>
          </p>
        </div>
        <dl class="facts">
          <div>
            <dt>words</dt>
            <dd>{stats().words.toLocaleString()}</dd>
          </div>
          <div>
            <dt>ayahs</dt>
            <dd>{stats().ayahs}</dd>
          </div>
          <div title="Words a minute while reciting">
            <dt>words/min</dt>
            <dd>{stats().rate || "–"}</dd>
          </div>
          <div title="Half the usual length of this reciter's natural madd, which is two counts">
            <dt>one count</dt>
            <dd>{props.recording.count_s ? ms(props.recording.count_s) : "–"}</dd>
          </div>
          <div title="Words timed sound by sound by the phone-level aligner; the rest have the engine's rougher letter times">
            <dt>timed by sound</dt>
            <dd>{Math.round(stats().fine * 100)}%</dd>
          </div>
          <div title={`Made ${props.recording.made}, in ${props.recording.took.toFixed(1)} s`}>
            <dt>engine</dt>
            <dd>{Math.round(props.recording.seconds / props.recording.took)}× real time</dd>
          </div>
        </dl>
        <div class="switches">
          <Show when={reference()}>
            {(r) => (
              <label title={`Show ${r().source}'s word timings beside the engine's: its word marked in the text, and its words on a line of their own at the foot`}>
                <input type="checkbox" checked={both()} onChange={(e) => setBoth(e.currentTarget.checked)} /> {r().source}'s timings
              </label>
            )}
          </Show>
          <label title="Colour the letters a tajweed rule governs">
            <input type="checkbox" checked={tajweed()} onChange={(e) => setTajweed(e.currentTarget.checked)} /> tajweed
          </label>
          <label title="Draw the sound. The whole recording is decoded for it.">
            <input type="checkbox" checked={sound()} onChange={(e) => setSound(e.currentTarget.checked)} /> sound
          </label>
          <button class="icon" title={side() ? "Hide the lists" : "Show the lists: shared sounds, things to check, tajweed"} onClick={() => setSide(!side())}>
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path d="M4 5h16v14H4zM6 7v10h7V7zM15 7v10h3V7z" fill-rule="evenodd" />
            </svg>
          </button>
        </div>
      </header>

      <div class="middle">
        <main class={["reader", { tajweed: tajweed() }]} ref={(el) => (reader = el)}>
          <Show when={!words().length && !rows().length}>
            <p class="empty">No Quran found in this recording.</p>
          </Show>
          <For each={rows()} keyed={(r) => r.key}>
            {(row) => (
              <Show when={ayah(row())} fallback={<div class={["note", (row() as { tone: string }).tone]}>{(row() as { text: string }).text}</div>}>
                {(r) => (
                  <>
                    <Show when={r().opens}>
                      <h3 class="surah">
                        <span>{r().opens}</span> {surahName(r().opens)}
                      </h3>
                    </Show>
                    <div class={["ayah", { repeat: r().block.repeat }]}>
                      <button class="ref" title="Play from here" onClick={() => seek(r().block.start)}>
                        {r().block.basmala ? "basmala" : `${r().block.surah}:${r().block.ayah}`}
                        <small>
                          {clock(r().block.start)} · {(r().block.end - r().block.start).toFixed(1)} s
                        </small>
                        <Show when={r().block.missing}>
                          <small class="missing" title="The ayah has these words, but nothing was heard for them here">
                            {r().block.missing} not heard
                          </small>
                        </Show>
                        <Show when={r().block.repeat}>
                          <em>went back</em>
                        </Show>
                      </button>
                      <p dir="rtl">
                        <For each={r().block.words} keyed={(w) => w.index}>
                          {(w, k) => (
                            <>
                              <Show when={w().pause}>
                                <span
                                  class={["pause", { unsigned: w().sign === null }]}
                                  dir="ltr"
                                  title={`A stop of ${w().pause.toFixed(1)} s. ${w().sign ? `The mushaf marks "${w().sign}" here.` : w().sign === null ? "No stopping sign is written here." : ""}`}
                                >
                                  {w().pause.toFixed(1)}
                                </span>{" "}
                              </Show>
                              <span
                                id={`w${w().index}`}
                                class={["word", { now: current() === w().index, unsure: unsure(w().word) }]}
                                title={wordTitle(w().word)}
                                onClick={() => seek(w().word.start)}
                              >
                                <For each={w().word.parts} keyed={false}>
                                  {(part, n) => (
                                    <span
                                      id={`l${w().index}_${n}`}
                                      class={part().rule ? `t-${RULES[part().rule!].group}` : undefined}
                                      title={part().rule ? RULES[part().rule!].name : undefined}
                                    >
                                      {part().text}
                                    </span>
                                  )}
                                </For>
                              </span>
                              <Show when={k() + 1 < r().block.words.length && joins()[w().tie]} fallback={" "}>
                                {(join) => (
                                  <span id={`t${w().index}`} class={["tie", `t-${RULES[join().rule].group}`, { rough: !join().fine }]} title={tieTitle(join())}>
                                    {" "}
                                  </span>
                                )}
                              </Show>
                            </>
                          )}
                        </For>
                      </p>
                    </div>
                  </>
                )}
              </Show>
            )}
          </For>
        </main>
        <Show when={side()}>
          <Side
            tab={tab() === "ref" && !reference() ? "joins" : tab()}
            onTab={setTab}
            apart={reference() ? apart() : undefined}
            source={reference()?.source ?? ""}
            ours={props.recording.words}
            words={words()}
            joins={joins()}
            sounding={sounding()?.join ?? null}
            unit={props.recording.count_s}
            stops={props.recording.stops ?? []}
            passed={props.recording.passed ?? []}
            checks={checks()}
            kept={kept()}
            onSeek={seek}
            onRule={nextWith}
          />
        </Show>
      </div>

      <section class="dock">
        <Lane
          line={line()}
          words={words()}
          joins={joins()}
          time={time()}
          current={current()}
          sounding={sounding()}
          samples={samples()}
          tajweed={tajweed()}
          other={other()}
          otherNow={theirCurrent()}
          onSeek={seek}
        />
        <Readout
          other={other()}
          otherNow={theirCurrent()}
          words={words()}
          time={time()}
          current={current()}
          sounding={sounding()}
          through={through()}
          unit={props.recording.count_s}
          line={line()}
          span={span()}
          spans={SPANS}
          onSpan={setSpan}
        />
        <Transport
          playing={playing()}
          time={time()}
          seconds={props.recording.seconds}
          rate={rate()}
          follow={follow()}
          onToggle={toggle}
          onStep={step}
          onRate={setRate}
          onFollow={setFollow}
        >
          <Scrubber
            seconds={props.recording.seconds}
            time={time()}
            blocks={blocks()}
            formulas={props.recording.formulas ?? []}
            doubts={doubts()}
            samples={samples()}
            onSeek={seek}
          />
        </Transport>
        <audio
          ref={(el) => (audio = el)}
          preload="metadata"
          onTimeUpdate={() => setTime(audio.currentTime)}
          onSeeked={() => setTime(audio.currentTime)}
          onEmptied={() => setTime(0)}
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
        />
      </section>
    </div>
  );
}
