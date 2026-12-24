/**
 * The right-hand PDF panel: which citation is open, and which books have been opened this session
 * (they stay loaded so switching back is instant).
 */
import { createContext, useCallback, useContext, useMemo, useState, type ReactNode } from "react";
import type { Book, Citation } from "@/types";

export interface PdfTarget {
  citation: Citation;
  /** Bumps on every click, so clicking the same citation again jumps back to its page. */
  nonce: number;
}

interface PdfPanelState {
  /** null = panel closed. */
  target: PdfTarget | null;
  /** Books opened this session, in the order they were first opened. */
  books: Book[];
  open: (citation: Citation) => void;
  close: () => void;
}

/** Beside the chat only when there's room for sidebar + a readable chat + the panel. */
export const PDF_SIDE_BY_SIDE = "(min-width: 1200px)";
export const PDF_WIDTH_KEY = "mbbs.pdfWidth";
export const PDF_MIN_WIDTH = 380;
export const PDF_DEFAULT_WIDTH = 560;
const SIDEBAR_AND_CHAT = 280 + 440;
export const pdfMaxWidth = () => Math.max(PDF_MIN_WIDTH, window.innerWidth - SIDEBAR_AND_CHAT);
/** The panel width the student last chose, limited to what fits this window. */
export const pdfPanelWidth = (saved = Number(localStorage.getItem(PDF_WIDTH_KEY)) || PDF_DEFAULT_WIDTH) =>
  Math.min(Math.max(saved, PDF_MIN_WIDTH), pdfMaxWidth());

const PdfPanelContext = createContext<PdfPanelState | null>(null);

export function PdfPanelProvider({ children }: { children: ReactNode }) {
  const [target, setTarget] = useState<PdfTarget | null>(null);
  const [books, setBooks] = useState<Book[]>([]);

  const open = useCallback((citation: Citation) => {
    setBooks((b) => (b.includes(citation.book) ? b : [...b, citation.book]));
    setTarget((t) => ({ citation, nonce: (t?.nonce ?? 0) + 1 }));
  }, []);
  const close = useCallback(() => setTarget(null), []);

  const value = useMemo(() => ({ target, books, open, close }), [target, books, open, close]);
  return <PdfPanelContext.Provider value={value}>{children}</PdfPanelContext.Provider>;
}

export function usePdfPanel(): PdfPanelState {
  const ctx = useContext(PdfPanelContext);
  if (!ctx) throw new Error("usePdfPanel must be used inside <PdfPanelProvider>");
  return ctx;
}
