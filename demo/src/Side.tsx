import { createEffect, createMemo, For, Show } from "solid-js";
import { clock, type Join, type Rule, RULES, type Stop, type Word } from "./api";
import { signed } from "./Dock";
import { agreement, type Apart, type Check, type Kept, ms, refOf } from "./model";

export type Tab = "joins" | "stops" | "tajweed" | "check" | "ref";

const MOST = 200; // how many of the words furthest apart are listed

const short = (rule: Rule) => RULES[rule].name.split(",")[0];

/** Lists to go through a recording by, beside its text: the sounds two words share, where the
 *  reciter stopped, how each tajweed rule was kept, and the places worth checking by ear. A
 *  row plays from there. */
export function Side(props: {
  tab: Tab;
  onTab: (tab: Tab) => void;
  apart?: Apart[]; // how far the engine and someone else's timings are apart, word by word
  source: string; // whose those are
  ours: Word[]; // the words with the engine's own times, whichever the page is following
  words: Word[];
  joins: Join[];
  sounding: Join | null; // the shared sound being recited now
  unit: number | null | undefined; // seconds in one count, for this reciter
  stops: Stop[];
  passed: { word: number; at: number; sign: string }[];
  checks: Check[];
  kept: Kept[];
  onSeek: (time: number) => void;
  onRule: (rule: Rule) => void;
}) {
  let list!: HTMLDivElement;
  const heard = () => props.joins.filter((j) => j.fine).length;
  const counts = (seconds: number) => (props.unit ? `${(seconds / props.unit).toFixed(1)} counts` : ms(seconds));
  // The letters of a word, with those that take part in the join in the rule's colour.
  const lettered = (word: Word, taking: number[], rule: Rule) => (
    <span class="ar" dir="rtl">
      <For each={word.parts} keyed={false}>
        {(part, k) => <span class={taking.includes(k) ? `t-${RULES[rule].group}` : undefined}>{part().text}</span>}
      </For>
    </span>
  );
  // Bring the shared sound being recited into view in its list.
  createEffect(
    () => (props.tab === "joins" ? props.sounding : null),
    (join) => {
      if (join) list.querySelector(`[data-join="${join.words[0]}"]`)?.scrollIntoView({ block: "nearest" });
    },
  );

  // Stops inside an ayah are the ones a reader chooses; an ayah's end is a stop by itself.
  const inside = createMemo(() => props.stops.filter((s) => s.where === "inside"));
  const told = createMemo(() => {
    const all = inside();
    const count = (test: (s: Stop) => boolean) => all.filter(test).length;
    const through = (sign: string) => props.passed.filter((p) => p.sign === sign).length;
    return {
      ends: props.stops.length - all.length,
      signed: count((s) => s.sign !== null),
      unsigned: count((s) => s.sign === null),
      back: count((s) => s.sign === null && s.then === "went back"),
      readOn: through("ayah end"),
      must: through("must stop"),
      saktah: through("saktah"),
    };
  });
  // Stops and the signs read through, in the order they came.
  const places = createMemo(() =>
    [
      ...inside().map((s) => ({ at: s.start, word: s.word, sign: s.sign, then: s.then as string, length: s.end === null ? null : s.end - s.start, missed: false })),
      ...props.passed.filter((p) => p.sign !== "ayah end").map((p) => ({ at: p.at, word: p.word, sign: p.sign, then: "read through", length: null, missed: true })),
    ].sort((a, b) => a.at - b.at),
  );
  const judged = () => props.kept.some((row) => row.short || row.long);
  const share = (part: number) => `${Math.round(part * 100)}%`;
  const compared = createMemo(() => {
    const apart = props.apart ?? [];
    return { words: apart.length, starts: agreement(apart.map((a) => a.start), [0.05, 0.1]), ends: agreement(apart.map((a) => a.end), [0.05, 0.1]) };
  });
  const furthest = createMemo(() => [...(props.apart ?? [])].sort((a, b) => Math.abs(b.start) - Math.abs(a.start)).slice(0, MOST));

  return (
    <aside class="side">
      <nav class={["tabs", { compared: !!props.apart }]}>
        <button class={{ on: props.tab === "joins" }} onClick={() => props.onTab("joins")}>
          Shared <small>{props.joins.length}</small>
        </button>
        <button class={{ on: props.tab === "stops" }} onClick={() => props.onTab("stops")}>
          Stops <small>{inside().length}</small>
        </button>
        <button class={{ on: props.tab === "tajweed" }} onClick={() => props.onTab("tajweed")}>
          Tajweed
        </button>
        <button class={{ on: props.tab === "check" }} onClick={() => props.onTab("check")}>
          {props.apart ? "Check" : "To check"} <small>{props.checks.length}</small>
        </button>
        <Show when={props.apart}>
          <button class={{ on: props.tab === "ref" }} onClick={() => props.onTab("ref")}>
            {props.source}
          </button>
        </Show>
      </nav>
      <div class="list" ref={(el) => (list = el)}>
        <Show when={props.tab === "joins"}>
          <p class="about">
            One sound in two words: a noon merged into the next word's first letter or hidden before it, a long vowel drawn out before a
            hamza. The letters taking part are coloured.{" "}
            <Show when={props.joins.length} fallback="None in this recording.">
              <Show when={heard() < props.joins.length}>
                {heard()} of {props.joins.length} were timed sound by sound; the rest are timed roughly and marked ≈.
              </Show>
            </Show>
          </p>
          <For each={props.joins}>
            {(join) => (
              <button
                class={["row", "join", { on: props.sounding === join }]}
                data-join={join.words[0]}
                title={`${RULES[join.rule].name}${join.fine ? "" : ". Timed roughly, from the letters."}`}
                onClick={() => props.onSeek(Math.max(join.start - 0.6, props.words[join.words[0]].start))}
              >
                <span class="at">{clock(join.start)}</span>
                <span class="pair tajweed" dir="rtl">
                  {lettered(props.words[join.words[0]], join.from, join.rule)} {lettered(props.words[join.words[1]], join.into, join.rule)}
                </span>
                <span class={["what", `t-${RULES[join.rule].group}`]}>{short(join.rule)}</span>
                <span class="how">
                  {join.fine ? "" : "≈ "}
                  {join.sound ? counts(join.end - join.start) : ms(join.end - join.start)}
                </span>
              </button>
            )}
          </For>
        </Show>
        <Show when={props.tab === "stops"}>
          <p class="about">
            Where the reciter stopped inside an ayah, against the stopping signs written in the mushaf. Of {inside().length} such stops,{" "}
            {told().signed} were at a sign and {told().unsigned} where there is none
            <Show when={told().unsigned}> (after {told().back} of those the reciter went back before going on)</Show>. They also stopped
            at {told().ends} ayah ends and read on past {told().readOn}.
            <Show when={told().must || told().saktah}>
              {" "}
              Read through: {told().must} "must stop", {told().saktah} saktah.
            </Show>{" "}
            The colours in the text follow: a word stopped on takes the rules of stopping, one read on from the rules of joining.
          </p>
          <For each={places()}>
            {(place) => (
              <button class={["row", "stop"]} onClick={() => props.onSeek(Math.max(place.at - 1.5, 0))}>
                <span class="at">{clock(place.at)}</span>
                <span class="ar" dir="rtl">
                  {props.words[place.word].text}
                </span>
                <span class={["kind", { plain: place.sign !== null && !place.missed }]}>{place.sign ?? "no sign"}</span>
                <span class="how" title={refOf(props.words[place.word])}>
                  {place.then}
                  {place.length === null ? "" : ` · ${place.length.toFixed(1)} s`}
                </span>
              </button>
            )}
          </For>
        </Show>
        <Show when={props.tab === "tajweed"}>
          <p class="about">
            Each rule as it held in this recitation, on how many letters, and how long they were usually held, against what the rule asks.
            A row plays the next place it applies.{" "}
            <Show when={props.unit} fallback="Lengths need the phone-level timing, which this recording does not have.">
              <Show when={judged()}>
                The last column counts sounds held for under half the reciter's own usual length (↓) or over twice it (↑). Studio reciters
                here get about one in eleven marked that way, so a few mean little.
              </Show>
            </Show>
          </p>
          <div class="table">
            <span class="th">rule</span>
            <span class="th num">letters</span>
            <span class="th num">held</span>
            <span class="th num">asks</span>
            <span class="th num">off</span>
          </div>
          <For each={props.kept}>
            {(row) => (
              <button class="row table" title={RULES[row.rule].name} onClick={() => props.onRule(row.rule)}>
                <span class={["what", `t-${RULES[row.rule].group}`]}>{short(row.rule)}</span>
                <span class="num">{row.letters}</span>
                <span class="num">{row.held === null ? "–" : row.held.toFixed(1)}</span>
                <span class="num muted">{row.wanted ?? "–"}</span>
                <span class="num">{row.short || row.long ? `${row.short}↓ ${row.long}↑` : ""}</span>
              </button>
            )}
          </For>
        </Show>
        <Show when={props.tab === "check"}>
          <p class="about">
            Places worth hearing: where the reciter went back, where the model was unsure of a word, and stretches given no words.{" "}
            <Show when={!props.checks.length}>Nothing was flagged in this recording.</Show>
          </p>
          <For each={props.checks}>
            {(check) => (
              <button class={["row", "check"]} onClick={() => props.onSeek(Math.max(check.at - 0.5, 0))}>
                <span class="at">{clock(check.at)}</span>
                <span class={["kind", check.kind.replace(" ", "-")]}>{check.kind}</span>
                <span class="text">{check.text}</span>
                <span class="how">{check.detail}</span>
              </button>
            )}
          </For>
        </Show>
        <Show when={props.tab === "ref" && props.apart}>
          <p class="about">
            The engine's word timings against {props.source}'s for this recording, {compared().words.toLocaleString()} words. Neither is
            the truth: a row plays from just before the word, to hear which is nearer. Starts are {ms(compared().starts.median)} apart at
            the middle, {share(compared().starts.within[0])} within 50 ms and {share(compared().starts.within[1])} within 100 ms; ends{" "}
            {ms(compared().ends.median)}, {share(compared().ends.within[0])} and {share(compared().ends.within[1])}. Below, the{" "}
            {Math.min(MOST, compared().words)} words whose starts are furthest apart; "+" is the engine later.
          </p>
          <For each={furthest()}>
            {(a) => (
              <button class={["row", "check"]} onClick={() => props.onSeek(Math.max(Math.min(props.ours[a.word].start, props.ours[a.word].start - a.start) - 0.6, 0))}>
                <span class="at">{clock(props.ours[a.word].start)}</span>
                <span class={["kind", Math.abs(a.start) > 0.3 ? "went-back" : "unsure"]}>{signed(a.start)}</span>
                <span class="text">
                  {refOf(props.ours[a.word])}{" "}
                  <span class="ar" dir="rtl">
                    {props.ours[a.word].text}
                  </span>
                </span>
                <span class="how">end {signed(a.end)}</span>
              </button>
            )}
          </For>
        </Show>
      </div>
    </aside>
  );
}
