/** "850 ms" / "4.1 s" for step timings. */
export function formatMs(ms: number | null | undefined): string {
  if (ms == null) return "";
  return ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`;
}

/** "[1] Khurana Ophthalmology · Glaucoma · p. 221" */
export function citationLabel(c: { n: number; book_title: string; chapter: string; pages: string }): string {
  return `[${c.n}] ${c.book_title} · ${c.chapter} · ${c.pages}`;
}
