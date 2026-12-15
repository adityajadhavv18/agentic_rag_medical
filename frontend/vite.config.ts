import path from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { mockPdfPlugin } from "./mock-pdf-plugin.ts";

// `npm run dev` talks to the real backend (VITE_API_URL).
// `npm run dev:mock` (mode "mock") fakes the API in the browser and serves the real PDFs from ../corpus.
export default defineConfig(({ mode }) => ({
  plugins: [
    react(),
    tailwindcss(),
    ...(mode === "mock" ? [mockPdfPlugin(path.resolve(import.meta.dirname, "../corpus"))] : []),
  ],
  resolve: {
    alias: { "@": path.resolve(import.meta.dirname, "./src") },
  },
  server: { host: "localhost", port: 5173, strictPort: true },
}));
