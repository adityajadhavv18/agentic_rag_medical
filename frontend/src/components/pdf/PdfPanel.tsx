/**
 * Right-hand textbook viewer. A citation click opens that book's WHOLE PDF at citation.pdf_page; the student
 * can page freely through the entire book (no highlighting). PDFs are 29-291 MB, so pdf.js loads them by HTTP
 * Range requests (only the pages viewed). Books opened this session stay loaded (hidden) for instant switching.
 *
 * Wide screens: a resizable column beside the chat. Narrower screens: a sheet sliding in from the right.
 * Loaded lazily (react-pdf + pdf.js are big), the first time a citation is clicked.
 */
import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from "react";
import { Document, Page, pdfjs } from "react-pdf";
import workerSrc from "pdfjs-dist/legacy/build/pdf.worker.min.mjs?url";
import { useQuery } from "@tanstack/react-query";
import { AnimatePresence, motion } from "motion/react";
import {
  ChevronLeft,
  ChevronRight,
  FileWarning,
  Maximize2,
  RotateCw,
  Undo2,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import * as api from "@/api";
import { PdfLoader, citedLabel } from "@/components/pdf/PdfLoader";
import { Button } from "@/components/ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { BOOK_STYLES } from "@/lib/books";
import {
  PDF_DEFAULT_WIDTH as DEFAULT_WIDTH,
  PDF_MIN_WIDTH as MIN_WIDTH,
  PDF_SIDE_BY_SIDE as SIDE_BY_SIDE,
  PDF_WIDTH_KEY as WIDTH_KEY,
  pdfMaxWidth as maxWidth,
  usePdfPanel,
} from "@/lib/pdf-panel";
import { useMediaQuery } from "@/lib/use-media-query";
import { cn } from "@/lib/utils";
import type { Book, Citation } from "@/types";

pdfjs.GlobalWorkerOptions.workerSrc = workerSrc;

// Where pdf.js finds its helper files (pdf-assets-plugin.ts). Without wasmUrl, Khurana's JPEG 2000 pages stay blank.
const PDFJS_FILES = `${window.location.origin}/pdfjs-${pdfjs.version}`;
const PDFJS_OPTIONS = {
  wasmUrl: `${PDFJS_FILES}/wasm/`,
  iccUrl: `${PDFJS_FILES}/iccs/`,
  cMapUrl: `${PDFJS_FILES}/cmaps/`,
  standardFontDataUrl: `${PDFJS_FILES}/standard_fonts/`,
};

const ZOOMS = [0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3];
const ease = [0.22, 1, 0.36, 1] as const;

const clamp = (n: number, lo: number, hi: number) => Math.min(Math.max(n, lo), hi);

export default function PdfPanel() {
  const { target, books, close } = usePdfPanel();
  const sideBySide = useMediaQuery(SIDE_BY_SIDE);
  const isOpen = !!target;

  const [width, setWidth] = useState(() => Number(localStorage.getItem(WIDTH_KEY)) || DEFAULT_WIDTH);
  const [active, setActive] = useState<Book | null>(null);
  const [pages, setPages] = useState<Partial<Record<Book, number>>>({});
  const [counts, setCounts] = useState<Partial<Record<Book, number>>>({});
  const [cited, setCited] = useState<Partial<Record<Book, Citation>>>({});
  const [zoom, setZoom] = useState(1);
  const [bodyWidth, setBodyWidth] = useState(0);
  const bodyRef = useRef<HTMLDivElement>(null);
  const rootRef = useRef<HTMLDivElement>(null);

  // A citation was clicked: switch to its book and jump to its page.
  useEffect(() => {
    if (!target) return;
    const c = target.citation;
    setActive(c.book);
    setPages((p) => ({ ...p, [c.book]: c.pdf_page }));
    setCited((x) => ({ ...x, [c.book]: c }));
    bodyRef.current?.scrollTo({ top: 0 });
    if (!sideBySide) requestAnimationFrame(() => rootRef.current?.focus({ preventScroll: true }));
  }, [target?.nonce]); // eslint-disable-line react-hooks/exhaustive-deps

  // Measure the reading area (debounced, so resizing doesn't re-render the page every frame).
  useEffect(() => {
    const el = bodyRef.current;
    if (!el) return;
    let t: ReturnType<typeof setTimeout>;
    const ro = new ResizeObserver(([entry]) => {
      clearTimeout(t);
      t = setTimeout(() => setBodyWidth(entry.contentRect.width), 120);
    });
    ro.observe(el);
    return () => {
      clearTimeout(t);
      ro.disconnect();
    };
  }, []);

  const page = active ? (pages[active] ?? 1) : 1;
  const count = active ? counts[active] : undefined;
  const citation = active ? cited[active] : undefined;

  const goTo = useCallback(
    (n: number) => {
      if (!active) return;
      const max = counts[active] ?? n;
      const next = clamp(Math.round(n), 1, Math.max(1, max));
      setPages((p) => ({ ...p, [active]: next }));
      bodyRef.current?.scrollTo({ top: 0 });
    },
    [active, counts],
  );

  // After a zoom step, keep the view centred on the page instead of jumping to its left edge.
  const recenterPending = useRef(false);
  const recenter = useCallback(() => {
    if (!recenterPending.current) return;
    recenterPending.current = false;
    const el = bodyRef.current;
    if (el) el.scrollLeft = Math.max(0, (el.scrollWidth - el.clientWidth) / 2);
  }, []);

  const zoomBy = (dir: 1 | -1) => {
    recenterPending.current = true;
    setZoom((z) => {
      const i = ZOOMS.findIndex((v) => v >= z - 1e-6);
      return ZOOMS[clamp((i === -1 ? ZOOMS.length - 1 : i) + dir, 0, ZOOMS.length - 1)];
    });
  };
  const fitWidth = () => {
    recenterPending.current = true;
    setZoom(1);
  };

  function onKeyDown(e: KeyboardEvent) {
    if ((e.target as HTMLElement).closest("input, textarea")) return;
    if (e.key === "ArrowRight" || e.key === "PageDown") {
      e.preventDefault();
      goTo(page + 1);
    } else if (e.key === "ArrowLeft" || e.key === "PageUp") {
      e.preventDefault();
      goTo(page - 1);
    } else if (e.key === "+" || e.key === "=") {
      zoomBy(1);
    } else if (e.key === "-") {
      zoomBy(-1);
    } else if (e.key === "Escape") {
      close();
    }
  }

  const panelWidth = clamp(width, MIN_WIDTH, typeof window === "undefined" ? width : maxWidth());
  const pageWidth = Math.max(200, (bodyWidth - 32) * zoom);

  const viewer = (
    <div
      ref={rootRef}
      tabIndex={-1}
      onKeyDown={onKeyDown}
      role="region"
      aria-label="Textbook viewer"
      className="bg-card flex h-full flex-col outline-none"
    >
      <PanelHeader
        book={active}
        citation={citation}
        page={page}
        count={count}
        zoom={zoom}
        onClose={close}
        onPage={goTo}
        onZoom={zoomBy}
        onFit={fitWidth}
      />
      <div ref={bodyRef} className="bg-muted/60 relative min-h-0 flex-1 overflow-auto shadow-[inset_0_8px_12px_-12px_rgb(0_0_0/0.25)]">
        {books.map((b) => (
          <BookDocument
            key={b}
            book={b}
            hidden={b !== active}
            page={pages[b] ?? 1}
            cited={cited[b]}
            width={pageWidth}
            onCount={(n) => setCounts((c) => ({ ...c, [b]: n }))}
            onRendered={recenter}
          />
        ))}
      </div>
    </div>
  );

  if (sideBySide) {
    return (
      <motion.aside
        initial={false}
        animate={{ width: isOpen ? panelWidth : 0 }}
        transition={{ duration: 0.4, ease }}
        className="relative h-full shrink-0 overflow-hidden"
        aria-hidden={!isOpen}
        inert={!isOpen}
      >
        <div className="relative h-full py-2 pr-2 pl-1" style={{ width: panelWidth }}>
          <ResizeHandle width={panelWidth} onWidth={setWidth} />
          {/* Floating card, like the left sidebar. */}
          <div className="panel-surface h-full overflow-hidden">{viewer}</div>
        </div>
      </motion.aside>
    );
  }

  return (
    <>
      <AnimatePresence>
        {isOpen && (
          <motion.div
            key="backdrop"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.25 }}
            onClick={close}
            className="fixed inset-0 z-40 bg-black/40 backdrop-blur-[2px]"
            aria-hidden
          />
        )}
      </AnimatePresence>
      <motion.div
        initial={false}
        animate={{ x: isOpen ? 0 : "105%" }}
        transition={{ duration: 0.4, ease }}
        className="fixed inset-y-0 right-0 z-50 w-full overflow-hidden shadow-2xl sm:w-[min(640px,92vw)] sm:rounded-l-2xl sm:border-l"
        aria-hidden={!isOpen}
        inert={!isOpen}
        role="dialog"
        aria-modal={isOpen}
        aria-label="Textbook viewer"
      >
        <div className="h-full pt-[env(safe-area-inset-top)] pb-[env(safe-area-inset-bottom)]">{viewer}</div>
      </motion.div>
    </>
  );
}

// ---------- header + toolbar ----------

function ToolButton({ label, onClick, disabled, children }: { label: string; onClick: () => void; disabled?: boolean; children: ReactNode }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button variant="ghost" size="icon" className="size-8" aria-label={label} onClick={onClick} disabled={disabled}>
          {children}
        </Button>
      </TooltipTrigger>
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  );
}

function PanelHeader({
  book,
  citation,
  page,
  count,
  zoom,
  onClose,
  onPage,
  onZoom,
  onFit,
}: {
  book: Book | null;
  citation: Citation | undefined;
  page: number;
  count: number | undefined;
  zoom: number;
  onClose: () => void;
  onPage: (n: number) => void;
  onZoom: (dir: 1 | -1) => void;
  onFit: () => void;
}) {
  const s = book ? BOOK_STYLES[book] : null;
  const [draft, setDraft] = useState(String(page));
  useEffect(() => setDraft(String(page)), [page]);
  const awayFromCited = citation && page !== citation.pdf_page;

  function commitDraft() {
    const n = Number(draft);
    if (Number.isFinite(n) && n >= 1) onPage(n);
    else setDraft(String(page));
  }

  return (
    <header className="bg-card shrink-0 border-b">
      <motion.div
        key={book ?? "none"}
        initial={{ scaleX: 0 }}
        animate={{ scaleX: 1 }}
        transition={{ duration: 0.5, ease }}
        className={cn("h-1 origin-left", s?.solid ?? "bg-primary")}
        aria-hidden
      />
      <div className="flex items-start gap-3 px-4 pt-3 pb-2">
        <div className="min-w-0 flex-1">
          <AnimatePresence mode="wait" initial={false}>
            <motion.h2
              key={book ?? "none"}
              initial={{ opacity: 0, y: 4 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={{ duration: 0.2 }}
              className={cn("font-display truncate text-[1.08rem] font-semibold", s?.text)}
            >
              {s?.title ?? "Textbook"}
            </motion.h2>
          </AnimatePresence>
          {citation && (
            <p className="text-muted-foreground mt-0.5 truncate text-sm">
              {citation.chapter}
              {citation.section ? ` · ${citation.section}` : ""}
              <span className="text-foreground/80 font-medium"> · cited {citation.pages}</span>
            </p>
          )}
        </div>
        <Button variant="ghost" size="icon" className="-mt-0.5 -mr-1.5 size-8" aria-label="Close the book" onClick={onClose}>
          <X />
        </Button>
      </div>

      <div className="flex flex-wrap items-center gap-x-2 gap-y-1 px-2.5 pb-2">
        <div className="bg-muted/50 flex items-center gap-0.5 rounded-xl border p-0.5 shadow-xs">
          <ToolButton label="Previous page (←)" onClick={() => onPage(page - 1)} disabled={page <= 1}>
            <ChevronLeft />
          </ToolButton>
          <form
            className="flex items-center gap-1.5 text-sm"
            onSubmit={(e) => {
              e.preventDefault();
              commitDraft();
            }}
          >
            <label htmlFor="pdf-page" className="sr-only">
              Go to page
            </label>
            <input
              id="pdf-page"
              inputMode="numeric"
              value={draft}
              onChange={(e) => setDraft(e.target.value.replace(/\D/g, ""))}
              onBlur={commitDraft}
              onFocus={(e) => e.currentTarget.select()}
              className="bg-background focus-visible:ring-ring/50 h-7 w-14 rounded-lg border text-center text-base font-medium sm:text-sm tabular-nums shadow-xs outline-none focus-visible:ring-[3px]"
            />
            <span className="text-muted-foreground whitespace-nowrap tabular-nums">of {count ?? "…"}</span>
          </form>
          <ToolButton label="Next page (→)" onClick={() => onPage(page + 1)} disabled={!!count && page >= count}>
            <ChevronRight />
          </ToolButton>
        </div>

        <AnimatePresence>
          {awayFromCited && (
            <motion.div initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 0.9 }}>
              <Button variant="outline" size="sm" className="h-8 gap-1.5" onClick={() => onPage(citation.pdf_page)}>
                <Undo2 className="size-3.5" /> Cited page
              </Button>
            </motion.div>
          )}
        </AnimatePresence>

        <div className="bg-muted/50 ml-auto flex items-center gap-0.5 rounded-xl border p-0.5 shadow-xs">
          <ToolButton label="Zoom out (−)" onClick={() => onZoom(-1)} disabled={zoom <= ZOOMS[0]}>
            <ZoomOut />
          </ToolButton>
          <span className="text-muted-foreground w-11 text-center text-xs tabular-nums" aria-live="polite">
            {Math.round(zoom * 100)}%
          </span>
          <ToolButton label="Zoom in (+)" onClick={() => onZoom(1)} disabled={zoom >= ZOOMS.at(-1)!}>
            <ZoomIn />
          </ToolButton>
          <ToolButton label="Fit to width" onClick={onFit} disabled={zoom === 1}>
            <Maximize2 className="size-3.5" />
          </ToolButton>
        </div>
      </div>
    </header>
  );
}

// ---------- one book ----------

function BookDocument({
  book,
  hidden,
  page,
  cited,
  width,
  onCount,
  onRendered,
}: {
  book: Book;
  hidden: boolean;
  page: number;
  cited: Citation | undefined;
  width: number;
  onCount: (n: number) => void;
  /** Called after each page draw (used to re-centre the view after a zoom). */
  onRendered: () => void;
}) {
  const booksInfo = useQuery({ queryKey: ["books"], queryFn: api.listBooks, staleTime: Infinity });
  const url = booksInfo.data?.find((b) => b.book === book)?.pdf_url ?? `/books/${book}/pdf`;
  const source = useMemo(() => {
    const { file, options } = api.pdfSource(url);
    return { file, options: { ...options, ...PDFJS_OPTIONS } };
  }, [url]);
  const [attempt, setAttempt] = useState(0);
  const title = BOOK_STYLES[book].title;

  // The loader stays up until the page is really drawn (or failed), not just until its data arrived.
  const [opened, setOpened] = useState(false);
  const [settledPage, setSettledPage] = useState<number | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if (hidden) setSettledPage(null); // a hidden book drops its page and draws it again when shown
  }, [hidden]);
  const loading = !hidden && !failed && settledPage !== page;

  function retry() {
    setFailed(false);
    setOpened(false);
    setSettledPage(null);
    setAttempt((a) => a + 1);
  }

  return (
    // Not a flex-centred box: when zoomed wider than the panel, a centred flex item spills off the LEFT edge
    // where it can't be scrolled to. `mx-auto w-fit` centres when it fits and scrolls both ways when it doesn't.
    <div hidden={hidden} className="min-h-full w-max min-w-full p-4">
      <div className="relative mx-auto w-fit" style={loading ? { minWidth: width, minHeight: width * 1.35 } : undefined}>
        <Document
          key={attempt}
          // react-pdf 11 suspends by default: that hides this whole panel while loading, ignores `loading`/`error`
          // below, and a failed load would take the entire app down (no error boundary).
          suspense={false}
          file={source.file}
          options={source.options}
          onLoadSuccess={(pdf) => {
            setOpened(true);
            onCount(pdf.numPages);
          }}
          onLoadError={() => setFailed(true)}
          onSourceError={() => setFailed(true)}
          loading={null}
          error={
            <div className="text-muted-foreground flex flex-col items-center gap-3 py-24 text-center text-sm">
              <FileWarning className="size-6" />
              <p>Couldn't open {title}.</p>
              <Button variant="outline" size="sm" onClick={retry}>
                <RotateCw /> Try again
              </Button>
            </div>
          }
        >
          {!hidden && (
            <motion.div
              key={page}
              initial={{ opacity: 0.35 }}
              animate={{ opacity: 1 }}
              transition={{ duration: 0.25 }}
              className="overflow-hidden rounded-[3px] bg-white shadow-[0_4px_24px_-6px_rgb(0_0_0/0.25)] ring-1 ring-black/5"
            >
              <Page
                suspense={false}
                pageNumber={page}
                width={width}
                // Sharp on retina, but capped so a 300% zoom doesn't build a huge canvas.
                devicePixelRatio={Math.min(2, window.devicePixelRatio || 1)}
                onRenderSuccess={() => {
                  setSettledPage(page);
                  onRendered();
                }}
                onLoadError={() => setSettledPage(page)}
                onRenderError={() => setSettledPage(page)}
                renderTextLayer={false}
                renderAnnotationLayer={false}
                loading={<div style={{ width, height: width * 1.35 }} className="bg-white" />}
                error={<div className="text-muted-foreground p-10 text-sm">Couldn't show this page.</div>}
              />
            </motion.div>
          )}
        </Document>
        <AnimatePresence>
          {loading && (
            <motion.div
              key={attempt}
              className="absolute inset-0 z-10"
              // Turning a page is usually quick: wait a moment, so the loader doesn't flash on every turn.
              initial={{ opacity: opened ? 0 : 1 }}
              animate={{ opacity: 1, transition: { duration: 0.15, delay: opened ? 0.2 : 0 } }}
              exit={{ opacity: 0, transition: { duration: 0.25 } }}
            >
              <PdfLoader book={book} label={cited?.pdf_page === page ? citedLabel(cited.pages) : `Opening page ${page}`} />
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  );
}

// ---------- resize ----------

function ResizeHandle({ width, onWidth }: { width: number; onWidth: (w: number) => void }) {
  const [dragging, setDragging] = useState(false);

  function save(w: number) {
    localStorage.setItem(WIDTH_KEY, String(Math.round(w)));
  }
  function onPointerDown(e: PointerEvent<HTMLDivElement>) {
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragging(true);
    document.body.style.userSelect = "none";
  }
  function onPointerMove(e: PointerEvent<HTMLDivElement>) {
    if (!dragging) return;
    onWidth(clamp(window.innerWidth - e.clientX, MIN_WIDTH, maxWidth()));
  }
  function onPointerUp(e: PointerEvent<HTMLDivElement>) {
    if (!dragging) return;
    e.currentTarget.releasePointerCapture(e.pointerId);
    setDragging(false);
    document.body.style.userSelect = "";
    save(clamp(window.innerWidth - e.clientX, MIN_WIDTH, maxWidth()));
  }

  return (
    <div
      role="separator"
      aria-orientation="vertical"
      aria-label="Resize the textbook panel"
      aria-valuenow={Math.round(width)}
      aria-valuemin={MIN_WIDTH}
      aria-valuemax={Math.round(maxWidth())}
      tabIndex={0}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onDoubleClick={() => {
        onWidth(DEFAULT_WIDTH);
        save(DEFAULT_WIDTH);
      }}
      onKeyDown={(e) => {
        const step = e.shiftKey ? 96 : 32;
        if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
          e.preventDefault();
          const w = clamp(width + (e.key === "ArrowLeft" ? step : -step), MIN_WIDTH, maxWidth());
          onWidth(w);
          save(w);
        }
      }}
      className="group absolute inset-y-0 -left-1 z-20 flex w-3 cursor-col-resize justify-center outline-none"
    >
      <span
        className={cn(
          "h-full w-px transition-[background-color,width] duration-150",
          "group-hover:bg-primary/50 group-focus-visible:bg-primary group-hover:w-0.5 group-focus-visible:w-0.5",
          dragging && "bg-primary w-0.5",
        )}
      />
    </div>
  );
}
