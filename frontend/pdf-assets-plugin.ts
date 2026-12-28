/**
 * Serves pdf.js's helper files at /pdfjs-<version>/. The viewer downloads one only when a page needs it.
 * wasm/ is the important one: Khurana's pages are JPEG 2000 scans, and without openjpeg.wasm they stay blank.
 * In `npm run dev` they come straight from node_modules; `npm run build` copies them into dist/.
 */
import fs from "node:fs";
import path from "node:path";
import type { Connect, Plugin } from "vite";

const ROOT = path.resolve(import.meta.dirname, "node_modules/pdfjs-dist");
const FOLDERS = ["wasm", "iccs", "cmaps", "standard_fonts"];
const { version } = JSON.parse(fs.readFileSync(path.join(ROOT, "package.json"), "utf8")) as { version: string };
const BASE = `pdfjs-${version}`;

const TYPES: Record<string, string> = { ".wasm": "application/wasm", ".js": "text/javascript" };

const files = () => FOLDERS.flatMap((dir) => fs.readdirSync(path.join(ROOT, dir)).map((name) => `${dir}/${name}`));

export function pdfAssetsPlugin(): Plugin {
  const known = new Set(files());
  const serve: Connect.NextHandleFunction = (req, res, next) => {
    const name = req.url?.split("?")[0].replace(`/${BASE}/`, "") ?? "";
    if (!known.has(name)) return next();
    res.setHeader("Content-Type", TYPES[path.extname(name)] ?? "application/octet-stream");
    fs.createReadStream(path.join(ROOT, name)).pipe(res);
  };
  return {
    name: "pdf-assets",
    configureServer(server) {
      server.middlewares.use(serve);
    },
    generateBundle() {
      for (const name of known)
        this.emitFile({ type: "asset", fileName: `${BASE}/${name}`, source: fs.readFileSync(path.join(ROOT, name)) });
    },
  };
}
