/**
 * Mock mode only (`npm run dev:mock`): the Vite dev server answers GET/HEAD /books/:book/pdf
 * straight from the real textbook PDFs in ../corpus, the same address the backend uses.
 *
 * It supports HTTP Range requests (206 Partial Content), so pdf.js fetches only the pages
 * being looked at, never the whole 291 MB file. The PDFs stay on this Mac: corpus/ is git-ignored.
 */
import fs from "node:fs";
import path from "node:path";
import type { IncomingMessage, ServerResponse } from "node:http";
import type { Plugin } from "vite";

// Book id -> file name in corpus/ (same mapping as the backend's chunks: K.pdf is Park, A.pdf is Khurana).
const BOOK_FILES: Record<string, string> = {
  park_psm: "K.pdf",
  khurana_ophthal: "A.pdf",
  dhingra_ent: "P_L_Dhingra.pdf",
  bardale_fmt: "Rajesh_Bardale_Principles_of_Forensic_Me_261010_104043.pdf",
};

const ROUTE = /^\/books\/([a-z_]+)\/pdf(?:\?.*)?$/;

export function mockPdfPlugin(corpusDir: string): Plugin {
  const handler = (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    const match = req.url ? ROUTE.exec(req.url) : null;
    if (!match || (req.method !== "GET" && req.method !== "HEAD")) return next();

    const file = BOOK_FILES[match[1]];
    const filePath = file ? path.join(corpusDir, file) : "";
    if (!file || !fs.existsSync(filePath)) {
      res.statusCode = 404;
      res.setHeader("Content-Type", "application/json");
      res.end(JSON.stringify({ detail: "Book not found" }));
      return;
    }

    const size = fs.statSync(filePath).size;
    res.setHeader("Content-Type", "application/pdf");
    res.setHeader("Accept-Ranges", "bytes");
    res.setHeader("Cache-Control", "private, max-age=86400");

    // "Range: bytes=START-END" (END optional). Anything else gets the whole file.
    const range = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range ?? "");
    let start = 0;
    let end = size - 1;
    if (range && (range[1] || range[2])) {
      if (range[1]) {
        start = Number(range[1]);
        end = range[2] ? Math.min(Number(range[2]), size - 1) : size - 1;
      } else {
        start = Math.max(size - Number(range[2]), 0); // "bytes=-500" = the last 500 bytes
      }
      if (start > end || start >= size) {
        res.statusCode = 416;
        res.setHeader("Content-Range", `bytes */${size}`);
        res.end();
        return;
      }
      res.statusCode = 206;
      res.setHeader("Content-Range", `bytes ${start}-${end}/${size}`);
    }
    res.setHeader("Content-Length", String(end - start + 1));

    if (req.method === "HEAD") {
      res.end();
      return;
    }
    fs.createReadStream(filePath, { start, end }).pipe(res);
  };

  return {
    name: "mock-textbook-pdfs",
    configureServer(server) {
      server.middlewares.use(handler);
    },
    configurePreviewServer(server) {
      server.middlewares.use(handler);
    },
  };
}
