/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Backend base URL (dev: http://127.0.0.1:8000). */
  readonly VITE_API_URL?: string;
  /** "1" = fake every API call in the browser (npm run dev:mock). */
  readonly VITE_MOCK?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
