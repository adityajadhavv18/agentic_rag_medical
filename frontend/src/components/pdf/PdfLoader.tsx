/**
 * What the student sees between clicking a citation and seeing the page: a sheet of paper with faint text lines
 * and a small book turning its pages, in that textbook's colour. The same loader covers all three waits
 * (viewer code, opening the book, drawing the page), so it reads as one step.
 *
 * Kept apart from PdfPanel (react-pdf + pdf.js, loaded lazily) so it can show while that is still downloading.
 */
import { useEffect, useState } from "react";
import { BOOK_STYLES } from "@/lib/books";
import { PDF_SIDE_BY_SIDE, pdfPanelWidth, usePdfPanel } from "@/lib/pdf-panel";
import { useMediaQuery } from "@/lib/use-media-query";
import { cn } from "@/lib/utils";
import type { Book } from "@/types";

const SLOW_AFTER_MS = 8000;
/** Widths of the faint text lines, in %: two paragraphs, each ending in a short line. */
const LINES = [96, 100, 93, 98, 58, 0, 100, 95, 99, 91, 97, 42];

export function PdfLoader({ book, label }: { book: Book; label: string }) {
  const s = BOOK_STYLES[book];
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    const t = setTimeout(() => setSlow(true), SLOW_AFTER_MS);
    return () => clearTimeout(t);
  }, []);

  return (
    // White in dark mode too, like the scanned page that replaces it.
    <div role="status" className="relative h-full w-full overflow-hidden rounded-[3px] bg-white shadow-[0_4px_24px_-6px_rgb(0_0_0/0.25)] ring-1 ring-black/5">
      <div className="space-y-[2.2%] px-[10%] pt-[11%]" aria-hidden>
        <div className="mb-[6%] h-4 w-1/2 rounded bg-slate-200/80" />
        {[...LINES, 0, ...LINES].map((w, i) => (
          <div key={i} className="h-2 rounded-full bg-slate-100" style={{ width: `${w}%` }} />
        ))}
      </div>
      <div className="absolute inset-x-0 top-[24%] flex justify-center px-4">
        <div className="flex max-w-full flex-col items-center gap-3 rounded-2xl bg-white/95 px-7 py-5 text-center shadow-[0_8px_30px_-10px_rgb(6_40_70/0.3)] ring-1 ring-black/5">
          <div className="book-flip" aria-hidden>
            <span className={cn("book-flip-cover", s.solid)} />
            <span className="book-flip-page" />
            <span className="book-flip-page" />
            <span className="book-flip-page" />
          </div>
          <div>
            <p className="font-display text-[0.98rem] font-semibold text-slate-800">{s.short}</p>
            <p className="mt-0.5 text-sm text-slate-500">{label}</p>
            {slow && <p className="mt-1 text-xs text-slate-500">Still loading, the connection is slow</p>}
          </div>
        </div>
      </div>
    </div>
  );
}

/** Stands in for the whole panel on the first click, while the viewer's code downloads. */
export function PdfPanelFallback() {
  const { target } = usePdfPanel();
  const sideBySide = useMediaQuery(PDF_SIDE_BY_SIDE);
  if (!target) return null;
  const c = target.citation;
  const body = (
    <div className="bg-card flex h-full flex-col">
      <div className={cn("h-1 shrink-0", BOOK_STYLES[c.book].solid)} />
      <div className="bg-muted/60 min-h-0 flex-1 overflow-hidden p-4">
        <PdfLoader book={c.book} label={citedLabel(c.pages)} />
      </div>
    </div>
  );
  return sideBySide ? (
    <aside className="h-full shrink-0 py-2 pr-2 pl-1" style={{ width: pdfPanelWidth() }}>
      <div className="panel-surface h-full overflow-hidden">{body}</div>
    </aside>
  ) : (
    <div className="fixed inset-y-0 right-0 z-50 w-full overflow-hidden shadow-2xl sm:w-[min(640px,92vw)] sm:rounded-l-2xl sm:border-l">{body}</div>
  );
}

export const citedLabel = (pages: string) => `Opening the cited page, ${pages}`;
