import { createMemo, createSignal, Errored, For, isPending, Loading, onSettled, refresh, Show } from "solid-js";
import { STATIC, clock, fetchOverview, fetchOverviews, fetchRecording, fetchRecordings, kindOf, pretty, rangeOf, surahName, type Summary } from "./api";
import { Compare } from "./Compare";
import { Player } from "./Player";

const ALL = "all:"; // in the address before the name of an overview, where one is in view and not a recording

const KINDS = ["Reciters", "From quran.com", "From YouTube", "Yours", "Learners"];
// The group a recording is listed under already says where it is from.
const titleOf = (r: { name: string; title?: string | null }) => (r.title ?? pretty(r.name)).replace(/^(YouTube|Learner clip): /, "");

/** "1 h 55" or "7 min" or "40 s". */
const hours = (seconds: number) => {
  const m = Math.round(seconds / 60);
  return seconds < 60 ? `${Math.round(seconds)} s` : m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, "0")}`;
};

export function App() {
  // The recording in view is named in the address, so that a reload or a link comes back to it.
  const [picked, setPicked] = createSignal<string | undefined>(decodeURIComponent(location.hash.slice(1)) || undefined);
  const [updated, setUpdated] = createSignal("");
  const [library, setLibrary] = createSignal(window.innerWidth >= 1000);
  const [query, setQuery] = createSignal("");
  const recordings = createMemo(() => fetchRecordings());
  const overviews = createMemo(() => fetchOverviews());
  const together = createMemo(() => {
    const choice = picked();
    return choice?.startsWith(ALL) && overviews().some((o) => ALL + o.name === choice) ? choice.slice(ALL.length) : undefined;
  });
  const name = createMemo(() => {
    const list = recordings();
    const choice = picked();
    return together() ? undefined : list.some((r) => r.name === choice) ? choice : list[0]?.name;
  });
  const recording = createMemo(() => {
    const n = name();
    return n ? fetchRecording(n) : undefined;
  });
  const overview = createMemo(() => {
    const n = together();
    return n ? fetchOverview(n) : undefined;
  });
  const groups = createMemo(() => {
    const wanted = query().trim().toLowerCase();
    const found = new Map<string, Summary[]>();
    for (const r of recordings()) {
      if (wanted && !`${titleOf(r)} ${r.name} ${rangeOf(r.first, r.last)}`.toLowerCase().includes(wanted)) continue;
      found.set(kindOf(r.name), [...(found.get(kindOf(r.name)) ?? []), r]);
    }
    return KINDS.filter((kind) => found.has(kind)).map((kind) => {
      // A reciter with many recordings (a whole Quran, say) is one row that opens on its surahs.
      const byTitle = new Map<string, Summary[]>();
      for (const r of found.get(kind)!) byTitle.set(titleOf(r), [...(byTitle.get(titleOf(r)) ?? []), r]);
      const rows = [...byTitle].map(([title, items]) => ({ title, items }));
      return { kind, count: found.get(kind)!.length, rows };
    });
  });
  // The reciter whose surahs are listed: the one being listened to, until another is opened.
  const [opened, setOpened] = createSignal<string | null | undefined>(undefined);
  const current = createMemo(() => {
    const r = recordings().find((r) => r.name === name());
    return r ? titleOf(r) : undefined;
  });
  const isOpen = (title: string) => !!query().trim() || (opened() === undefined ? current() : opened()) === title;
  const choose = (which: string) => {
    setPicked(which);
    history.replaceState(null, "", `#${encodeURIComponent(which)}`);
    if (window.innerWidth < 1000) setLibrary(false);
  };

  // The dev server says when a result file changed on disk; ask again and keep what is on screen
  // until the new answer is in.
  onSettled(() => {
    const changed = () => {
      refresh(recordings);
      refresh(recording);
      refresh(overviews);
      refresh(overview);
      setUpdated(new Date().toLocaleTimeString());
    };
    const moved = () => setPicked(decodeURIComponent(location.hash.slice(1)) || undefined);
    import.meta.hot?.on("results:changed", changed);
    window.addEventListener("hashchange", moved);
    return () => {
      import.meta.hot?.off("results:changed", changed);
      window.removeEventListener("hashchange", moved);
    };
  });

  return (
    <Errored fallback={(error) => <p class="empty">Could not load results: {String(error())}</p>}>
      <Loading fallback={<p class="empty">Loading…</p>}>
        <div class={["app", { "with-library": library() }]}>
          <aside class="library">
            <header>
              <h1>tawqit</h1>
              <Show
                when={!STATIC}
                fallback={<span class="live">{isPending(() => recording()) ? "loading…" : "every word and letter, timed"}</span>}
              >
                <span class="live" title="This page reloads its data whenever a result file changes">
                  <i /> {isPending(() => recording()) ? "loading…" : `live${updated() ? ` · ${updated()}` : ""}`}
                </span>
              </Show>
            </header>
            <input type="search" placeholder={`Search ${recordings().length} recordings`} value={query()} onInput={(e) => setQuery(e.currentTarget.value)} />
            <nav>
              <For each={groups()} keyed={(g) => g.kind}>
                {(group) => (
                  <>
                    <h2>
                      {group().kind} <small>{group().rows.length < group().count ? group().rows.length : group().count}</small>
                    </h2>
                    <Show when={group().kind === "From quran.com" && !query()}>
                      <For each={overviews()}>
                        {(o) => (
                          <button class={["all", { on: together() === o.name }]} onClick={() => choose(ALL + o.name)}>
                            <b>{o.title}: all against {o.source}</b>
                            <span>{o.recordings} recordings, compared together</span>
                          </button>
                        )}
                      </For>
                    </Show>
                    <For each={group().rows} keyed={(row) => row.title}>
                      {(row) => (
                        <Show
                          when={row().items.length > 3}
                          fallback={
                            <For each={row().items} keyed={(r) => r.name}>
                              {(r) => (
                                <button class={{ on: r().name === name(), nothing: !r().words }} onClick={() => choose(r().name)}>
                                  <b>{titleOf(r())}</b>
                                  <span>
                                    {rangeOf(r().first, r().last)} · {clock(r().seconds).slice(0, -2)}
                                  </span>
                                </button>
                              )}
                            </For>
                          }
                        >
                          <div class={["reciter", { open: isOpen(row().title), here: current() === row().title }]}>
                            <button class="who" onClick={() => setOpened(isOpen(row().title) && !query().trim() ? null : row().title)}>
                              <b>{row().title}</b>
                              <span>
                                {row().items.length} surahs · {hours(row().items.reduce((t, r) => t + r.seconds, 0))}
                              </span>
                            </button>
                            <Show when={isOpen(row().title)}>
                              <div class="surahs">
                                <For each={row().items} keyed={(r) => r.name}>
                                  {(r) => (
                                    <button class={{ on: r().name === name(), nothing: !r().words }} onClick={() => choose(r().name)} title={rangeOf(r().first, r().last)}>
                                      <i>{r().first.split(":")[0]}</i>
                                      <b>{r().first ? surahName(Number(r().first.split(":")[0])) : "nothing found"}</b>
                                      <small>{hours(r().seconds)}</small>
                                    </button>
                                  )}
                                </For>
                              </div>
                            </Show>
                          </div>
                        </Show>
                      )}
                    </For>
                  </>
                )}
              </For>
              <Show when={!groups().length}>
                <p class="empty">Nothing matches.</p>
              </Show>
            </nav>
            <Show when={STATIC}>
              <footer class="about">
                <p>Timed from the audio alone by tawqit: no hint of what is recited, no hand labelling. Recordings from QuranicAudio.</p>
                <div class="links">
                  <a href="https://huggingface.co/datasets/kkamranxyz/tawqit-quran-timings" target="_blank" rel="noopener">Dataset</a>
                  <a href="https://huggingface.co/kkamranxyz/tawqit-letters" target="_blank" rel="noopener">tawqit-letters</a>
                  <a href="https://huggingface.co/kkamranxyz/tawqit-edges" target="_blank" rel="noopener">tawqit-edges</a>
                  <a href="https://github.com/spa5k/tawqit" target="_blank" rel="noopener">Code</a>
                </div>
              </footer>
            </Show>
          </aside>
          <Show
            when={overview()}
            fallback={
              <Show
                when={recording()}
                fallback={
                  <p class="empty">
                    No results yet. Run <code>tawqit FILE.mp3</code> and they appear here.
                  </p>
                }
              >
                {(r) => <Player recording={r()} library={library()} onLibrary={() => setLibrary(!library())} />}
              </Show>
            }
          >
            {(o) => <Compare overview={o()} library={library()} onLibrary={() => setLibrary(!library())} onOpen={choose} />}
          </Show>
        </div>
      </Loading>
    </Errored>
  );
}
