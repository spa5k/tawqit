import { createReadStream, promises as fs, mkdirSync, watch } from "node:fs";
import type { ServerResponse } from "node:http";
import { join, resolve } from "node:path";
import solid from "@solidjs/vite-plugin";
import { defineConfig, type Plugin } from "vite";

// Where `tawqit` writes one JSON file per recording; TAWQIT_DEMO_DIR shows another folder of results.
const RESULTS = resolve(import.meta.dirname, process.env.TAWQIT_DEMO_DIR ?? "../data/demo");
const NAME = /^[\w.-]+$/;

function json(res: ServerResponse, status: number, body: unknown) {
  res.statusCode = status;
  res.setHeader("Content-Type", "application/json");
  res.end(JSON.stringify(body));
}

async function read(name: string) {
  return JSON.parse(await fs.readFile(join(RESULTS, `${name}.json`), "utf8"));
}

/** Serves the results and their audio, and tells the page whenever a result file changes. */
function results(): Plugin {
  return {
    name: "tawqit-results",
    configureServer(server) {
      mkdirSync(RESULTS, { recursive: true });
      const listed = new Map<string, { changed: number; summary: unknown }>();
      let timer: ReturnType<typeof setTimeout> | undefined;
      const watcher = watch(RESULTS, (_event, file) => {
        if (!file?.endsWith(".json")) return;
        clearTimeout(timer);
        timer = setTimeout(() => server.ws.send({ type: "custom", event: "results:changed" }), 150);
      });
      server.httpServer?.once("close", () => watcher.close());

      server.middlewares.use("/api", async (req, res, next) => {
        const [, kind, name] = (req.url ?? "").split("?")[0].split("/").map(decodeURIComponent);
        try {
          if (kind === "recordings" && !name) {
            const files = (await fs.readdir(RESULTS)).filter((f) => f.endsWith(".json")).sort();
            const list = await Promise.all(
              files.map(async (f) => {
                // A result is read whole to be listed, and some are megabytes: only when it has changed.
                const changed = (await fs.stat(join(RESULTS, f))).mtimeMs;
                const known = listed.get(f);
                if (known?.changed === changed) return known.summary;
                const r = await read(f.slice(0, -5));
                const words = r.words.filter((w: { word: number }) => w.word > 0);
                const summary = {
                  name: r.name,
                  title: r.title ?? null,
                  seconds: r.seconds,
                  made: r.made,
                  words: words.length,
                  first: words[0] ? `${words[0].surah}:${words[0].ayah}` : "",
                  last: words.length ? `${words.at(-1).surah}:${words.at(-1).ayah}` : "",
                };
                listed.set(f, { changed, summary });
                return summary;
              }),
            );
            return json(res, 200, list);
          }
          // A reciter's recordings taken together against someone else's timings of them.
          if (kind === "overviews") {
            const folder = join(RESULTS, "overview");
            if (name && NAME.test(name)) return json(res, 200, { name, ...JSON.parse(await fs.readFile(join(folder, `${name}.json`), "utf8")) });
            const files = (await fs.readdir(folder).catch(() => [] as string[])).filter((f) => f.endsWith(".json")).sort();
            const all = await Promise.all(
              files.map(async (f) => {
                const o = JSON.parse(await fs.readFile(join(folder, f), "utf8"));
                return { name: f.slice(0, -5), title: o.title, source: o.source, recordings: o.surahs.length };
              }),
            );
            return json(res, 200, all);
          }
          if (!name || !NAME.test(name)) return next();
          if (kind === "recordings") return json(res, 200, await read(name));
          if (kind === "audio") {
            // The page seeks by asking for byte ranges.
            // The engine writes a copy that seeks exactly; the original may not (see audio.py).
            const recording = await read(name);
            const path: string = recording.play ?? recording.audio;
            if (/^https?:\/\//.test(path)) {
              // A recording timed where it is published: passed on from there, ranges and all.
              const upstream = await fetch(path, { headers: req.headers.range ? { Range: req.headers.range } : {} });
              res.statusCode = upstream.status;
              for (const h of ["content-range", "content-length", "accept-ranges", "content-type"]) {
                const v = upstream.headers.get(h);
                if (v) res.setHeader(h, v);
              }
              if (!upstream.body) return res.end();
              const reader = upstream.body.getReader();
              for (;;) {
                const { done, value } = await reader.read();
                if (done) break;
                if (!res.write(value)) await new Promise((r) => res.once("drain", r));
              }
              return res.end();
            }
            const size = (await fs.stat(path)).size;
            const range = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range ?? "");
            let start = 0;
            let end = size - 1;
            if (range) {
              if (range[1]) start = Number(range[1]);
              else start = Math.max(size - Number(range[2]), 0); // "last n bytes"
              if (range[1] && range[2]) end = Math.min(Number(range[2]), size - 1);
              if (start > end) {
                res.statusCode = 416;
                res.setHeader("Content-Range", `bytes */${size}`);
                return res.end();
              }
              res.statusCode = 206;
              res.setHeader("Content-Range", `bytes ${start}-${end}/${size}`);
            }
            res.setHeader("Accept-Ranges", "bytes");
            res.setHeader("Content-Type", path.endsWith(".flac") ? "audio/flac" : "audio/mpeg");
            res.setHeader("Content-Length", end - start + 1);
            return createReadStream(path, { start, end }).pipe(res);
          }
          next();
        } catch (error) {
          json(res, 404, { error: String(error) });
        }
      });
    },
  };
}

export default defineConfig({
  plugins: [solid(), results()],
});
