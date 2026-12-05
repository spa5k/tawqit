import { createEffect, createMemo, createSignal, Errored, For, isPending, Loading, onSettled, refresh, Show } from "solid-js";
import { audioUrl, clock, countsFor, fetchRecording, fetchRecordings, LEGEND, type Recording, RULES, type Word } from "./api";

/** Consecutive words of one ayah, as they were recited. A repeat starts a new block. */
type Block = {
  key: string;
  surah: number;
  ayah: number;
  basmala: boolean;
  repeat: boolean;
  gapBefore: number; // seconds with no Quran in them since the block before
  start: number;
  end: number;
  words: { index: number; word: Word }[];
};

const GAP_S = 2.5;

function blocksOf(words: Word[]): Block[] {
  const blocks: Block[] = [];
  words.forEach((word, index) => {
    const last = blocks.at(-1);
    const sameAyah = last && last.surah === word.surah && last.ayah === word.ayah && !word.repeat;
    const gap = index ? word.start - words[index - 1].end : word.start;
    if (last && sameAyah && gap < GAP_S) {
      last.words.push({ index, word });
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
      start: word.start,
      end: word.end,
      words: [{ index, word }],
    });
  });
  return blocks;
}

/** The word being spoken at `time`, or -1 in a pause. */
function wordAt(words: Word[], time: number): number {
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

export function App() {
  const [picked, setPicked] = createSignal<string>();
  const [updated, setUpdated] = createSignal("");
  const recordings = createMemo(() => fetchRecordings());
  const name = createMemo(() => {
    const list = recordings();
    const choice = picked();
    return list.some((r) => r.name === choice) ? choice : list[0]?.name;
  });
  const recording = createMemo(() => {
    const n = name();
    return n ? fetchRecording(n) : undefined;
  });

  // The dev server says when a result file changed on disk; ask again and keep what is on screen
  // until the new answer is in.
  onSettled(() => {
    const changed = () => {
      refresh(recordings);
      refresh(recording);
      setUpdated(new Date().toLocaleTimeString());
    };
    import.meta.hot?.on("results:changed", changed);
    return () => import.meta.hot?.off("results:changed", changed);
  });

  return (
    <Errored fallback={(error) => <p class="note">Could not load results: {String(error())}</p>}>
      <Loading fallback={<p class="note">Loading…</p>}>
        <header class="top">
          <h1>tawqit</h1>
          <select onChange={(e) => setPicked(e.currentTarget.value)}>
            <For each={recordings()} keyed={(r) => r.name}>
              {(r) => (
                <option value={r().name} selected={r().name === name()}>
                  {r().title ?? r().name} — {r().words ? `${r().first} to ${r().last}` : "no Quran found"}, {clock(r().seconds)}
                </option>
              )}
            </For>
          </select>
          <span class="live" title="This page reloads its data whenever a result file changes">
            <i /> {isPending(() => recording()) ? "loading…" : `live${updated() ? ` · updated ${updated()}` : ""}`}
          </span>
        </header>
        <Show
          when={recording()}
          fallback={
            <p class="note">
              No results yet. Run <code>tawqit FILE.mp3</code> and they appear here.
            </p>
          }
        >
          {(r) => <Player recording={r()} />}
        </Show>
      </Loading>
    </Errored>
  );
}

function Player(props: { recording: Recording }) {
  let audio!: HTMLAudioElement;
  const [time, setTime] = createSignal(0);
  const [follow, setFollow] = createSignal(true);
  const [tajweed, setTajweed] = createSignal(true);
  const words = createMemo(() => props.recording.words);
  const blocks = createMemo(() => blocksOf(words()));
  const current = createMemo(() => wordAt(words(), time()));
  // Which letter of that word is sounding, as [word, letter], or null.
  const letter = createMemo(
    () => {
      const index = current();
      const parts = index < 0 ? [] : words()[index].parts;
      if (!parts.length || parts[0].start === null) return null;
      let k = 0;
      while (k + 1 < parts.length && parts[k + 1].start! <= time()) k++;
      return [index, k] as const;
    },
    { equals: (a, b) => a?.[0] === b?.[0] && a?.[1] === b?.[1] },
  );
  const stats = createMemo(() => {
    const quran = words().filter((w) => w.word > 0);
    return {
      words: quran.length,
      ayahs: new Set(quran.map((w) => `${w.surah}:${w.ayah}`)).size,
      repeats: quran.filter((w) => w.repeat).length,
      unsure: quran.filter((w) => w.confidence < 0.5).length,
      fine: quran.filter((w) => w.fine).length,
    };
  });

  const seek = (to: number, play = true) => {
    audio.currentTime = Math.max(to, 0);
    setTime(audio.currentTime);
    if (play) void audio.play();
  };
  const step = (by: number) => {
    const list = words();
    const now = audio.currentTime;
    const at = list.findIndex((w) => w.end > now);
    const target = list[Math.min(Math.max((at < 0 ? list.length : at) + by, 0), list.length - 1)];
    if (target) seek(target.start, !audio.paused);
  };

  onSettled(() => {
    // The audio element reports its position only a few times a second; ask on every frame.
    let frame = requestAnimationFrame(function tick() {
      if (!audio.paused) setTime(audio.currentTime);
      frame = requestAnimationFrame(tick);
    });
    const key = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLSelectElement || e.target instanceof HTMLInputElement) return;
      if (e.code === "Space") audio.paused ? void audio.play() : audio.pause();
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

  // The letter sounding now, and how far through it we are (0 to 1).
  const part = createMemo(() => {
    const at = letter();
    return at ? words()[at[0]].parts[at[1]] : undefined;
  });
  const through = createMemo(() => {
    const p = part();
    if (!p || p.start === null || p.end <= p.start) return 0;
    return Math.min(Math.max((time() - p.start) / (p.end - p.start), 0), 1);
  });

  // Mark the sounding letter by hand: thousands of letters are on the page and only two change.
  // It fills as it is held, so a stretched sound can be seen stretching.
  let sounding: HTMLElement | null = null;
  createEffect(
    () => letter(),
    (now) => {
      sounding = now ? document.getElementById(`l${now[0]}_${now[1]}`) : null;
      sounding?.classList.add("on");
      return () => {
        sounding?.classList.remove("on");
        sounding?.style.removeProperty("--through");
        sounding = null;
      };
    },
  );
  createEffect(
    () => through(),
    (share) => sounding?.style.setProperty("--through", `${(share * 100).toFixed(1)}%`),
  );

  // Keep the word being spoken in view.
  createEffect(
    () => (follow() ? current() : -1),
    (index) => {
      if (index < 0) return;
      const el = document.getElementById(`w${index}`);
      if (!el) return;
      const box = el.getBoundingClientRect();
      const top = document.querySelector(".bar")?.getBoundingClientRect().bottom ?? 0;
      if (box.top < top + 24 || box.bottom > window.innerHeight - 80) {
        el.scrollIntoView({ block: "center", behavior: "smooth" });
      }
    },
  );

  return (
    <>
      <section class="bar">
        <audio
          ref={(el) => (audio = el)}
          src={audioUrl(props.recording.name)}
          controls
          preload="metadata"
          onTimeUpdate={() => setTime(audio.currentTime)}
          onSeeked={() => setTime(audio.currentTime)}
          onEmptied={() => setTime(0)}
        />
        <div
          class="timeline"
          title="Each band is one ayah as recited; blank stretches hold no Quran. Click to jump."
          onClick={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            seek(((e.clientX - box.left) / box.width) * props.recording.seconds);
          }}
        >
          <For each={blocks()} keyed={(b) => b.key}>
            {(b, i) => (
              <span
                class={["band", { odd: i() % 2 === 1, repeat: b().repeat, basmala: b().basmala }]}
                style={{
                  left: `${(b().start / props.recording.seconds) * 100}%`,
                  width: `${Math.max(((b().end - b().start) / props.recording.seconds) * 100, 0.1)}%`,
                }}
              />
            )}
          </For>
          <span class="head" style={{ left: `${(time() / props.recording.seconds) * 100}%` }} />
        </div>
        <div class="facts">
          <span>
            <b>{stats().words}</b> words
          </span>
          <span>
            <b>{stats().ayahs}</b> ayahs
          </span>
          <span title="Places where the reciter went back and read again">
            <b>{stats().repeats}</b> {stats().repeats === 1 ? "repeat" : "repeats"}
          </span>
          <span title="Words the model gave a confidence under 0.5; underlined below">
            <b>{stats().unsure}</b> unsure
          </span>
          <span title="Words timed sound by sound by the phone-level aligner; the rest have the engine's rougher letter times">
            <b>{stats().words ? Math.round((stats().fine / stats().words) * 100) : 0}%</b> timed by sound
          </span>
          <Show when={props.recording.count_s}>
            {(unit) => (
              <span title="Half the usual length of this reciter's natural madd, which is two counts">
                one count ≈ <b>{Math.round(unit() * 1000)} ms</b>
              </span>
            )}
          </Show>
          <span>
            <b>{clock(props.recording.seconds)}</b> in {props.recording.took.toFixed(1)} s (
            {Math.round(props.recording.seconds / props.recording.took)}× real time)
          </span>
          <span>made {props.recording.made}</span>
          <label>
            <input type="checkbox" checked={follow()} onChange={(e) => setFollow(e.currentTarget.checked)} /> follow
          </label>
        </div>
        <div class="legend">
          <label>
            <input type="checkbox" checked={tajweed()} onChange={(e) => setTajweed(e.currentTarget.checked)} /> tajweed
          </label>
          <Show when={tajweed()}>
            <For each={LEGEND}>{(entry) => <span class={`t-${entry.group}`}>{entry.label}</span>}</For>
          </Show>
        </div>
        <div class="now-line">
          <Show when={words()[current()]} fallback={<span class="muted">{clock(time())} — between words</span>}>
            {(w) => (
              <>
                <span class="ref">{w().word ? `${w().surah}:${w().ayah}:${w().word}` : "basmala"}</span>
                <span class="ar" dir="rtl">
                  {w().text}
                </span>
                <span>
                  {w().start.toFixed(2)} – {w().end.toFixed(2)} s
                </span>
                <span>{Math.round((w().end - w().start) * 1000)} ms</span>
                <span>confidence {w().confidence.toFixed(2)}</span>
                <Show when={letter()}>
                  {(at) => (
                    <span class="letter">
                      <span class="ar" dir="rtl">
                        {/* A tatweel on each side keeps the letter in its joined shape. */}
                        {`ـ${w().parts[at()[1]]?.text ?? ""}ـ`}
                      </span>
                      <Show
                        when={w().parts[at()[1]]?.rule}
                        fallback={<span class="muted">{part()?.sound === "vowel" ? "long vowel" : "no rule"}</span>}
                      >
                        {(rule) => <span class={`t-${RULES[rule()].group}`}>{RULES[rule()].name}</span>}
                      </Show>
                      <Show when={part()?.held}>
                        <span class="held">
                          <span class="meter">
                            <i style={{ width: `${through() * 100}%` }} />
                          </span>
                          held {part()!.held!.toFixed(2)} s
                          <Show when={props.recording.count_s}>
                            {(unit) => (
                              <>
                                {" "}
                                ≈ <b>{(part()!.held! / unit()).toFixed(1)} counts</b>
                              </>
                            )}
                          </Show>
                          <Show when={part()!.rule ? countsFor(part()!.rule!) : part()!.sound === "vowel" && "2"}>
                            {(counts) => <span class="muted">· rule: {counts()}</span>}
                          </Show>
                        </span>
                      </Show>
                    </span>
                  )}
                </Show>
              </>
            )}
          </Show>
        </div>
      </section>

      <main class={["text", { tajweed: tajweed() }]}>
        <For each={blocks()} keyed={(b) => b.key}>
          {(b) => (
            <>
              <Show when={b().gapBefore}>
                <div class="gap">{b().gapBefore.toFixed(1)} s with no Quran found</div>
              </Show>
              <div class={["ayah", { repeat: b().repeat }]}>
                <button class="ref" title="Play from here" onClick={() => seek(b().start)}>
                  {b().basmala ? "basmala" : `${b().surah}:${b().ayah}`}
                  <small>{clock(b().start)}</small>
                  <Show when={b().repeat}>
                    <em>went back</em>
                  </Show>
                </button>
                <p dir="rtl">
                  <For each={b().words} keyed={(w) => w.index}>
                    {(w) => (
                      <>
                      <span
                        id={`w${w().index}`}
                        class={["word", { now: current() === w().index, unsure: w().word.confidence < 0.5 }]}
                        title={`${w().word.start.toFixed(2)}–${w().word.end.toFixed(2)} s · confidence ${w().word.confidence.toFixed(2)}${w().word.fine ? "" : " · letters timed roughly"}`}
                        onClick={() => seek(w().word.start)}
                      >
                        <For each={w().word.parts} keyed={false}>
                          {(part, k) => (
                            <span
                              id={`l${w().index}_${k}`}
                              class={part().rule ? `t-${RULES[part().rule!].group}` : undefined}
                              title={part().rule ? RULES[part().rule!].name : undefined}
                            >
                              {part().text}
                            </span>
                          )}
                        </For>
                      </span>{" "}
                      </>
                    )}
                  </For>
                </p>
              </div>
            </>
          )}
        </For>
      </main>
    </>
  );
}
