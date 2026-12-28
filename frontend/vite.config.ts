import path from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { mockPdfPlugin } from "./mock-pdf-plugin.ts";
import { pdfAssetsPlugin } from "./pdf-assets-plugin.ts";

// `npm run dev` talks to the real backend (VITE_API_URL).
// `npm run dev:mock` (mode "mock") fakes the API in the browser and serves the real PDFs from ../corpus.
export default defineConfig(({ mode }) => ({
  plugins: [
    react(),
    tailwindcss(),
    pdfAssetsPlugin(),
    ...(mode === "mock" ? [mockPdfPlugin(path.resolve(import.meta.dirname, "../corpus"))] : []),
  ],
  resolve: {
    alias: [
      { find: "@", replacement: path.resolve(import.meta.dirname, "./src") },
      // react-pdf imports pdf.js's modern build, which needs the very newest browsers and fails on iPhones that are
      // a little behind. The legacy build is the same version with the missing features filled in. The worker
      // (PdfPanel.tsx) must be the legacy one too.
      { find: /^pdfjs-dist$/, replacement: "pdfjs-dist/legacy/build/pdf.mjs" },
    ],
  },
  server: { host: "localhost", port: 5173, strictPort: true },
}));
