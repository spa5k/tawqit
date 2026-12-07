import { createEffect, For, Show } from "solid-js";
import { clock, type Join, type Rule, RULES, type Word } from "./api";
import { type Check, type Kept, ms } from "./model";

export type Tab = "joins" | "check" | "tajweed";

const short = (rule: Rule) => RULES[rule].name.split(",")[0];

/** Lists to go through a recording by, beside its text: the sounds two words share, the
 *  places worth checking by ear, and how each tajweed rule was kept. A row plays from there. */
export function Side(props: {
  tab: Tab;
  onTab: (tab: Tab) => void;
  words: Word[];
  joins: Join[];
  sounding: Join | null; // the shared sound being recited now
  unit: number | null | undefined; // seconds in one count, for this reciter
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

  return (
    <aside class="side">
      <nav class="tabs">
        <button class={{ on: props.tab === "joins" }} onClick={() => props.onTab("joins")}>
          Shared sounds <small>{props.joins.length}</small>
        </button>
        <button class={{ on: props.tab === "check" }} onClick={() => props.onTab("check")}>
          To check <small>{props.checks.length}</small>
        </button>
        <button class={{ on: props.tab === "tajweed" }} onClick={() => props.onTab("tajweed")}>
          Tajweed
        </button>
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
        <Show when={props.tab === "tajweed"}>
          <p class="about">
            Each rule marked on the text recited, on how many letters, and the usual length they were held for, against what the rule asks.
            A row plays the next place it applies.{" "}
            <Show when={!props.unit}>Lengths in counts need the phone-level timing, which this recording does not have.</Show>
          </p>
          <div class="table">
            <span class="th">rule</span>
            <span class="th num">letters</span>
            <span class="th num">held</span>
            <span class="th num">asks</span>
          </div>
          <For each={props.kept}>
            {(row) => (
              <button class="row table" title={RULES[row.rule].name} onClick={() => props.onRule(row.rule)}>
                <span class={["what", `t-${RULES[row.rule].group}`]}>{short(row.rule)}</span>
                <span class="num">{row.letters}</span>
                <span class="num">{row.held === null ? "–" : row.held.toFixed(1)}</span>
                <span class="num muted">{row.wanted ?? "–"}</span>
              </button>
            )}
          </For>
        </Show>
      </div>
    </aside>
  );
}
