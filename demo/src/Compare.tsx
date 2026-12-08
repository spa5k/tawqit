import { createMemo, createSignal, For, Show } from "solid-js";
import { clock, type Overview, surahName } from "./api";

const W = 960; // every drawing is this wide in its own units, and scales with the page

const signed = (ms: number) => `${ms >= 0 ? "+" : "−"}${Math.abs(Math.round(ms))} ms`;
const at = (seconds: number) => clock(seconds).slice(0, -2);

/** All of one reciter's recordings set against someone else's timings of them: the same
 *  stretch of sound as each side times it, both against where the sound stops, and how far
 *  apart the two are. Neither is the truth; only the second drawing asks the recordings. */
export function Compare(props: { overview: Overview; library: boolean; onLibrary: () => void; onOpen: (name: string) => void }) {
  const o = () => props.overview;
  const [picked, setPicked] = createSignal(1);
  const example = createMemo(() => o().examples[Math.min(picked(), o().examples.length - 1)]);

  // The stretch of sound: loudness along the top, then a row of words for each side.
  const lane = createMemo(() => {
    const ex = example();
    const left = 96;
    const x = (t: number) => left + ((W - left) * (t - ex.from)) / (ex.to - ex.from);
    let sound = `M${x(ex.from)},76`;
    [...ex.level].forEach((c, i) => (sound += `L${x(ex.from + i * ex.step).toFixed(1)},${(76 - (Number(c) / 9) * 64).toFixed(1)}`));
    const row = (key: "ours" | "theirs") =>
      ex.words.flatMap((w) => {
        const span = w[key];
        if (!span) return [];
        const [a, b] = [Math.max(span[0], ex.from), Math.min(span[1], ex.to)];
        return b > a ? [{ w, x: x(a) + 1, width: Math.max(x(b) - x(a) - 2, 1.5) }] : [];
      });
    const seconds: number[] = [];
    for (let t = Math.ceil(ex.from); t <= ex.to; t++) seconds.push(t);
    return { x, sound: `${sound}L${x(ex.to)},76z`, ours: row("ours"), theirs: row("theirs"), seconds };
  });
  const told = (w: Overview["examples"][number]["words"][number]) =>
    `${w.ref} · the engine ${w.ours[0].toFixed(2)}–${w.ours[1].toFixed(2)} s` +
    (w.theirs
      ? ` · ${o().source} ${w.theirs[0].toFixed(2)}–${w.theirs[1].toFixed(2)} s · their start ${signed((w.theirs[0] - w.ours[0]) * 1000)}, their end ${signed((w.theirs[1] - w.ours[1]) * 1000)}`
      : ` · ${o().source} has no segment for it`);

  // Against where the sound stops: the share of ayah ends within each distance of it.
  const ends = createMemo(() => {
    const e = o().ends;
    if (!e) return undefined;
    const [left, right, top, bottom] = [48, 16, 12, 250];
    const x = (ms: number) => left + ((W - left - right) * ms) / e.limits[e.limits.length - 1];
    const y = (share: number) => top + (bottom - top) * (1 - share / 100);
    const line = (values: number[]) => values.map((v, i) => `${x(e.limits[i]).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
    const step = x(e.limits[1]) - x(e.limits[0]);
    return { e, x, y, ours: line(e.ours), theirs: line(e.theirs), step, k100: e.limits.indexOf(100), k300: e.limits.indexOf(300) };
  });

  // The gap through the longest recordings.
  const drift = createMemo(() => {
    const series = o().drift;
    const all = series.flatMap((s) => s.points.map((p) => p[1]));
    const [lo, hi] = [Math.floor(Math.min(...all, 0) / 500) * 500, Math.ceil(Math.max(...all, 0) / 500) * 500];
    const minutes = Math.ceil(Math.max(...series.flatMap((s) => s.points.map((p) => p[0]))) / 30) * 30;
    const [left, right, top, bottom] = [70, 16, 12, 230];
    const x = (m: number) => left + ((W - left - right) * m) / minutes;
    const y = (ms: number) => top + ((bottom - top) * (hi - ms)) / (hi - lo);
    const levels: number[] = [];
    for (let v = lo; v <= hi; v += 500) levels.push(v);
    const marks: number[] = [];
    for (let m = 0; m <= minutes; m += 30) marks.push(m);
    return { series, x, y, levels, marks, left, right, bottom };
  });
  const INKS = ["var(--ink)", "var(--warn)", "var(--muted)"];

  // How far apart the two put a word's start.
  const apart = createMemo(() => {
    const a = o().apart;
    const [left, right, top, bottom] = [56, 16, 22, 190];
    const most = Math.max(...a.counts);
    const wide = (W - left - right) / a.counts.length;
    const x = (ms: number) => left + ((W - left - right) * (ms - a.from)) / (a.counts.length * a.step);
    const y = (count: number) => top + (bottom - top) * (1 - count / most);
    const round = most > 4000 ? 2000 : most > 400 ? 200 : 20;
    const levels = [0, round, 2 * round].filter((v) => v <= most);
    const marks: number[] = [];
    for (let v = Math.ceil(a.from / 1000) * 1000; v <= a.from + a.counts.length * a.step; v += 1000) marks.push(v);
    return { a, x, y, wide, left, bottom, top, levels, marks };
  });

  return (
    <div class="work compare">
      <header class="head">
        <button class="icon" title={props.library ? "Hide the list of recordings" : "Show the list of recordings"} onClick={props.onLibrary}>
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d="M4 6h16v2H4zM4 11h16v2H4zM4 16h16v2H4z" />
          </svg>
        </button>
        <div class="title">
          <h2>
            {o().title}: the engine against {o().source}
          </h2>
          <p>
            {o().surahs.length} recordings · {o().apart.words.toLocaleString()} words timed by both
          </p>
        </div>
        <dl class="facts">
          <For each={o().figures}>
            {(row) => (
              <div title={`${row[0]}: ${row[1].toLocaleString()} compared, ${row[3]}% within 100 ms, ${row[4]}% over 300 ms`}>
                <dt>{row[0].replace("the two against each other", "apart").replace(" against the sound", "")}</dt>
                <dd>{row[2]} ms</dd>
              </div>
            )}
          </For>
        </dl>
      </header>

      <main class="compare-body">
        <section>
          <h3>The same seconds of sound, timed twice</h3>
          <p>The grey shape is how loud the recording is. Each bar is one word, from where it is said to start to where it is said to end.</p>
          <div class="chips">
            <For each={o().examples}>
              {(ex, i) => (
                <button class={{ on: i() === picked() }} onClick={() => setPicked(i())}>
                  {surahName(ex.surah)}, {at(ex.from)} in
                </button>
              )}
            </For>
            <button class="open" onClick={() => props.onOpen(o().surahs.find((s) => s.surah === example().surah)!.name)}>
              Open {surahName(example().surah)} to hear it
            </button>
          </div>
          <svg viewBox={`0 0 ${W} 206`} role="img" aria-label="One stretch of recitation as each side times its words">
            <path d={lane().sound} class="sound" />
            <text x="0" y="72" class="axis">
              sound
            </text>
            <For each={lane().seconds}>
              {(t) => (
                <>
                  <line x1={lane().x(t)} x2={lane().x(t)} y1="10" y2="178" class="grid" />
                  <text x={lane().x(t)} y="198" text-anchor="middle" class="axis">
                    {at(t)}
                  </text>
                </>
              )}
            </For>
            <text x="0" y="112" class="name">
              the engine
            </text>
            <text x="0" y="160" class="name">
              {o().source}
            </text>
            <For each={[{ rows: lane().ours, y: 88, tone: "ours" }, { rows: lane().theirs, y: 136, tone: "theirs" }]}>
              {(side) => (
                <For each={side.rows}>
                  {(bar) => (
                    <g>
                      <title>{told(bar.w)}</title>
                      <rect x={bar.x} y={side.y} width={bar.width} height="38" rx="4" class={side.tone} />
                      <Show when={bar.width >= 14 + bar.w.text.length * 6}>
                        <text x={bar.x + bar.width / 2} y={side.y + 26} text-anchor="middle" direction="rtl" class={["word-on", side.tone]}>
                          {bar.w.text}
                        </text>
                      </Show>
                    </g>
                  )}
                </For>
              )}
            </For>
          </svg>
        </section>

        <Show when={ends()}>
          {(c) => (
            <section>
              <h3>Against the recording: where an ayah's last word ends</h3>
              <p>
                The share of {c().e.ayahs.toLocaleString()} ayah ends placed within a given distance of where the sound stops, read off the
                loudness of each recording. Within 100 ms: the engine {Math.round(c().e.ours[c().k100])}%, {o().source}{" "}
                {Math.round(c().e.theirs[c().k100])}%. Within 300 ms: {Math.round(c().e.ours[c().k300])}% and {Math.round(c().e.theirs[c().k300])}%.
                These recordings echo, so the place itself is known only to some tens of milliseconds.
              </p>
              <div class="key">
                <span class="ours">the engine</span>
                <span class="theirs">{o().source}</span>
              </div>
              <svg viewBox={`0 0 ${W} 290`} role="img" aria-label="Share of ayah ends within each distance of where the sound stops">
                <For each={[0, 25, 50, 75, 100]}>
                  {(v) => (
                    <>
                      <line x1="48" x2={W - 16} y1={c().y(v)} y2={c().y(v)} class={v ? "grid" : "base"} />
                      <text x="40" y={c().y(v) + 4} text-anchor="end" class="axis">
                        {v}%
                      </text>
                    </>
                  )}
                </For>
                <For each={c().e.limits.filter((v) => v % 250 === 0)}>
                  {(v) => (
                    <text x={c().x(v)} y="270" text-anchor={v === c().e.limits[c().e.limits.length - 1] ? "end" : "middle"} class="axis">
                      {v ? `${v} ms` : "0"}
                    </text>
                  )}
                </For>
                <text x={W / 2} y="288" text-anchor="middle" class="axis">
                  distance from where the sound stops
                </text>
                <polyline points={c().theirs} class="line theirs" />
                <polyline points={c().ours} class="line ours" />
                <For each={[c().k100, c().k300]}>
                  {(k) => (
                    <>
                      <circle cx={c().x(c().e.limits[k])} cy={c().y(c().e.theirs[k])} r="5" class="dot theirs" />
                      <circle cx={c().x(c().e.limits[k])} cy={c().y(c().e.ours[k])} r="5" class="dot ours" />
                    </>
                  )}
                </For>
                <For each={c().e.limits}>
                  {(limit, k) => (
                    <rect x={c().x(limit) - c().step / 2} y="12" width={c().step} height="238" class="hit">
                      <title>{`Within ${limit} ms of where the sound stops: the engine ${c().e.ours[k()]}%, ${o().source} ${c().e.theirs[k()]}%`}</title>
                    </rect>
                  )}
                </For>
              </svg>
            </section>
          )}
        </Show>

        <section>
          <h3>The gap between the two through the longest recordings</h3>
          <p>The engine's start of a word less {o().source}'s, at the middle of each five minutes. At zero the two agree.</p>
          <div class="key">
            <For each={drift().series}>{(s, k) => <span style={{ color: INKS[k()] }}>{surahName(s.surah)}</span>}</For>
          </div>
          <svg viewBox={`0 0 ${W} 270`} role="img" aria-label="The gap between the two timings through the longest recordings">
            <For each={drift().levels}>
              {(v) => (
                <>
                  <line x1={drift().left} x2={W - drift().right} y1={drift().y(v)} y2={drift().y(v)} class={v ? "grid" : "base"} />
                  <text x={drift().left - 8} y={drift().y(v) + 4} text-anchor="end" class="axis">
                    {v ? signed(v) : "0"}
                  </text>
                </>
              )}
            </For>
            <For each={drift().marks}>
              {(m) => (
                <text x={drift().x(m)} y="250" text-anchor="middle" class="axis">
                  {m}
                </text>
              )}
            </For>
            <text x={(drift().left + W - drift().right) / 2} y="268" text-anchor="middle" class="axis">
              minutes into the recording
            </text>
            <For each={drift().series}>
              {(s, k) => (
                <>
                  <polyline points={s.points.map((p) => `${drift().x(p[0]).toFixed(1)},${drift().y(p[1]).toFixed(1)}`).join(" ")} class="line" style={{ stroke: INKS[k()] }} />
                  <circle cx={drift().x(s.points[s.points.length - 1][0])} cy={drift().y(s.points[s.points.length - 1][1])} r="5" class="dot" style={{ fill: INKS[k()] }} />
                  <For each={s.points}>
                    {(p) => (
                      <circle cx={drift().x(p[0])} cy={drift().y(p[1])} r="12" class="hit">
                        <title>{`${surahName(s.surah)}, minutes ${p[0] - 2.5} to ${p[0] + 2.5}: ${signed(p[1])}`}</title>
                      </circle>
                    )}
                  </For>
                </>
              )}
            </For>
          </svg>
        </section>

        <section>
          <h3>How far apart the two put a word's start</h3>
          <p>
            The engine's start less {o().source}'s for {apart().a.words.toLocaleString()} words, in steps of {apart().a.step} ms. To the right the
            engine is later. {apart().a.beyond.toLocaleString()} words lie beyond the ends.
          </p>
          <svg viewBox={`0 0 ${W} 226`} role="img" aria-label="How the differences between the two timings of a word's start are spread">
            <For each={apart().levels}>
              {(v) => (
                <>
                  <line x1={apart().left} x2={W - 16} y1={apart().y(v)} y2={apart().y(v)} class={v ? "grid" : "base"} />
                  <text x={apart().left - 8} y={apart().y(v) + 4} text-anchor="end" class="axis">
                    {v.toLocaleString()}
                  </text>
                </>
              )}
            </For>
            <For each={apart().a.counts}>
              {(count, i) => (
                <Show when={count}>
                  <rect x={apart().left + i() * apart().wide + 1} y={apart().y(count)} width={apart().wide - 2} height={apart().bottom - apart().y(count)} rx="2" class="bar">
                    <title>{`${count.toLocaleString()} words: ${signed(apart().a.from + i() * apart().a.step)} to ${signed(apart().a.from + (i() + 1) * apart().a.step)}`}</title>
                  </rect>
                </Show>
              )}
            </For>
            <For each={apart().marks}>
              {(v) => (
                <text x={apart().x(v)} y="210" text-anchor="middle" class="axis">
                  {v ? `${v > 0 ? "+" : "−"}${Math.abs(v) / 1000} s` : "same"}
                </text>
              )}
            </For>
            <line x1={apart().x(0)} x2={apart().x(0)} y1={apart().top} y2={apart().bottom} class="base" />
            <line x1={apart().x(apart().a.median)} x2={apart().x(apart().a.median)} y1={apart().top - 8} y2={apart().bottom} class="median" />
            <text x={apart().x(apart().a.median) + 8} y={apart().top - 2} class="name">
              the middle one: {signed(apart().a.median)}
            </text>
          </svg>
        </section>

        <section>
          <h3>Surah by surah</h3>
          <p>How far apart the two put a word's start in each recording. A row opens the recording, where either can be followed by ear.</p>
          <div class="surahs">
            <For each={o().surahs}>
              {(s) => (
                <button onClick={() => props.onOpen(s.name)} title={`Open ${surahName(s.surah)}`}>
                  <b>
                    {s.surah} {surahName(s.surah)}
                  </b>
                  <span>{s.minutes.toFixed(s.minutes < 10 ? 1 : 0)} min</span>
                  <span>{s.median === null ? "–" : `${s.median} ms apart`}</span>
                  <span>{s.within === null ? "" : `${Math.round(s.within)}% within 100 ms`}</span>
                </button>
              )}
            </For>
          </div>
        </section>
      </main>
    </div>
  );
}
