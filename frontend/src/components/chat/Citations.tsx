/**
 * Citations: inline markers ([1] -> a small superscript chip) inside the markdown answer, and the
 * "Sources" row below it (one chip per citation, coloured by book). Clicking either opens the PDF panel.
 */
import { memo, useMemo } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { BookOpen } from "lucide-react";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { BOOK_STYLES } from "@/lib/books";
import { cn } from "@/lib/utils";
import type { Citation } from "@/types";

/** "[1]" / "[2][3]" -> markdown links "#cite-1", which the `a` renderer turns into chips. */
function linkMarkers(text: string): string {
  return text.replace(/\[(\d{1,3})\](?!\(|:)/g, (_, n: string) => `[${n}](#cite-${n})`);
}

function tooltipText(c: Citation) {
  return [c.book_title, c.chapter, c.section, c.pages].filter(Boolean).join(" · ");
}

export const AnswerMarkdown = memo(function AnswerMarkdown({
  text,
  citations,
  onMarker,
}: {
  text: string;
  citations: Citation[];
  onMarker: (c: Citation) => void;
}) {
  const components = useMemo<Components>(
    () => ({
      a({ href, children }) {
        const m = /^#cite-(\d+)$/.exec(href ?? "");
        if (m) {
          const c = citations.find((x) => x.n === Number(m[1]));
          if (!c) return <sup className="text-muted-foreground">[{m[1]}]</sup>;
          return <CitationMarker citation={c} onClick={() => onMarker(c)} />;
        }
        return (
          <a href={href} target="_blank" rel="noopener noreferrer">
            {children}
          </a>
        );
      },
    }),
    [citations, onMarker],
  );

  return (
    <div className="answer-prose">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
        {linkMarkers(text)}
      </ReactMarkdown>
    </div>
  );
});

function CitationMarker({ citation, onClick }: { citation: Citation; onClick: () => void }) {
  const s = BOOK_STYLES[citation.book];
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <button
          type="button"
          data-cite
          onClick={onClick}
          aria-label={`Source ${citation.n}: ${tooltipText(citation)}. Open in the book.`}
          className={cn(
            "mx-px inline-grid h-[1.15rem] min-w-[1.15rem] -translate-y-[0.35em] place-items-center rounded-[5px] border px-1",
            "text-[0.68rem] leading-none font-semibold tabular-nums align-baseline",
            "transition-[transform,box-shadow,filter] duration-150 hover:-translate-y-[0.45em] hover:shadow-sm hover:brightness-[0.97]",
            "focus-visible:ring-ring outline-none focus-visible:ring-2 active:scale-95",
            s.chip,
          )}
        >
          {citation.n}
        </button>
      </TooltipTrigger>
      <TooltipContent side="top" className="max-w-xs">
        {tooltipText(citation)}
      </TooltipContent>
    </Tooltip>
  );
}

export function SourcesRow({
  citations,
  flash,
  onOpen,
  idPrefix,
}: {
  citations: Citation[];
  /** Citation number to highlight (from a marker click) + a counter that restarts the animation. */
  flash: { n: number; key: number } | null;
  onOpen: (c: Citation) => void;
  idPrefix: string;
}) {
  if (!citations.length) return null;
  return (
    <div className="mt-4 border-t pt-3.5">
      <h3 className="text-muted-foreground mb-2 flex items-center gap-1.5 text-xs font-medium tracking-wide uppercase">
        <BookOpen className="size-3.5" /> Sources
      </h3>
      <ul className="flex flex-wrap gap-2">
        {citations.map((c) => {
          const s = BOOK_STYLES[c.book];
          const flashing = flash?.n === c.n;
          return (
            <li key={c.n} id={`${idPrefix}-src-${c.n}`} className="max-w-full min-w-0">
              <button
                type="button"
                key={flashing ? flash.key : undefined}
                onClick={() => onOpen(c)}
                title={tooltipText(c)}
                aria-label={`Open source ${c.n}: ${tooltipText(c)}`}
                className={cn(
                  "group/chip flex max-w-full min-w-0 items-center gap-1.5 rounded-lg border px-2.5 py-1 text-left text-xs font-medium",
                  "transition-[transform,box-shadow,filter] duration-200 hover:-translate-y-px hover:shadow-sm hover:brightness-[0.97]",
                  "focus-visible:ring-ring outline-none focus-visible:ring-2 active:scale-[0.98]",
                  s.chip,
                  flashing && "animate-chip-flash",
                )}
              >
                <span className={cn("size-1.5 shrink-0 rounded-full", s.solid)} aria-hidden />
                <span className="tabular-nums">[{c.n}]</span>
                <span className="min-w-0 truncate">
                  {c.book_title}
                  <span className="opacity-60"> · </span>
                  <span className="@max-md:hidden">
                    {c.chapter}
                    <span className="opacity-60"> · </span>
                  </span>
                  {c.pages}
                </span>
              </button>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
