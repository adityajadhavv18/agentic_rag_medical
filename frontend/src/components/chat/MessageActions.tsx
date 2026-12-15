/**
 * Under an answer / "I don't know": copy, thumbs up/down (down opens an optional comment), "Search the web",
 * and "Show steps". Web results appear in a box clearly marked as NOT from the textbooks.
 */
import { useState, type ReactNode } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { AnimatePresence, motion } from "motion/react";
import { Check, ChevronDown, Copy, ExternalLink, Globe, Loader2, ThumbsDown, ThumbsUp, TriangleAlert } from "lucide-react";
import { toast } from "sonner";
import * as api from "@/api";
import { StepTimeline } from "@/components/chat/StepTimeline";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { patchMessage } from "@/lib/cache";
import { cn } from "@/lib/utils";
import type { Message, Step, WebSearch } from "@/types";

const ease = [0.22, 1, 0.36, 1] as const;

function IconAction({
  label,
  onClick,
  active,
  disabled,
  children,
}: {
  label: string;
  onClick: () => void;
  active?: boolean;
  disabled?: boolean;
  children: ReactNode;
}) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button
          variant="ghost"
          size="icon"
          aria-label={label}
          aria-pressed={active}
          disabled={disabled}
          onClick={onClick}
          className={cn("text-muted-foreground hover:text-foreground size-8", active && "text-primary hover:text-primary")}
        >
          {children}
        </Button>
      </TooltipTrigger>
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  );
}

export function MessageActions({
  message,
  conversationId,
  copyText,
  steps,
}: {
  message: Message;
  conversationId: string;
  copyText: string;
  steps: Step[];
}) {
  const qc = useQueryClient();
  const [copied, setCopied] = useState(false);
  const [commenting, setCommenting] = useState(false);
  const [comment, setComment] = useState("");
  const [showSteps, setShowSteps] = useState(false);
  const [webError, setWebError] = useState<string | null>(null);
  const [showWeb, setShowWeb] = useState(!!message.web_results);

  const feedback = useMutation({
    mutationFn: ({ rating, comment }: { rating: "up" | "down"; comment?: string }) =>
      api.sendFeedback(message.id, rating, comment),
    onMutate: ({ rating }) => {
      const before = message.feedback ?? null;
      patchMessage(qc, conversationId, message.id, { feedback: rating });
      return { before };
    },
    onError: (err, _v, ctx) => {
      patchMessage(qc, conversationId, message.id, { feedback: ctx?.before ?? null });
      toast.error(err instanceof api.ApiError ? err.detail : "Couldn't save your feedback.");
    },
  });

  const web = useMutation({
    mutationFn: () => api.webSearch(message.id),
    onMutate: () => {
      setWebError(null);
      setShowWeb(true);
    },
    onSuccess: (res) => patchMessage(qc, conversationId, message.id, { web_results: res }),
    onError: (err) => {
      const detail = err instanceof api.ApiError ? err.detail : "Web search is unavailable right now. Please try again later.";
      if (err instanceof api.ApiError && err.status === 503) setWebError(detail);
      else {
        setShowWeb(false);
        toast.error(detail);
      }
    },
  });

  async function copy() {
    try {
      await navigator.clipboard.writeText(copyText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      toast.error("Couldn't copy. Select the text and copy it instead.");
    }
  }

  function rate(rating: "up" | "down") {
    if (rating === "down") {
      setCommenting(true);
      if (message.feedback !== "down") feedback.mutate({ rating });
      return;
    }
    setCommenting(false);
    if (message.feedback !== "up") {
      feedback.mutate({ rating }, { onSuccess: () => toast.success("Thanks for the feedback") });
    }
  }

  function sendComment() {
    const text = comment.trim();
    setCommenting(false);
    if (!text) return;
    feedback.mutate({ rating: "down", comment: text }, { onSuccess: () => toast.success("Thanks, that helps us improve") });
    setComment("");
  }

  const results = message.web_results;

  return (
    <div className="mt-2">
      <div className="flex flex-wrap items-center gap-0.5">
        <IconAction label={copied ? "Copied" : "Copy"} onClick={copy}>
          <AnimatePresence mode="wait" initial={false}>
            <motion.span
              key={copied ? "y" : "n"}
              initial={{ scale: 0.6, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              exit={{ scale: 0.6, opacity: 0 }}
              transition={{ duration: 0.15 }}
            >
              {copied ? <Check className="text-primary size-4" /> : <Copy className="size-4" />}
            </motion.span>
          </AnimatePresence>
        </IconAction>
        <IconAction label="Good answer" active={message.feedback === "up"} onClick={() => rate("up")}>
          <ThumbsUp className={cn("size-4", message.feedback === "up" && "fill-current")} />
        </IconAction>
        <IconAction label="Bad answer" active={message.feedback === "down"} onClick={() => rate("down")}>
          <ThumbsDown className={cn("size-4", message.feedback === "down" && "fill-current")} />
        </IconAction>

        <span className="bg-border mx-1.5 h-4 w-px" aria-hidden />

        {results ? (
          <Button
            variant="ghost"
            size="sm"
            className="text-muted-foreground hover:text-foreground h-8 gap-1.5 px-2.5"
            aria-expanded={showWeb}
            onClick={() => setShowWeb((v) => !v)}
          >
            <Globe className="size-4" /> {showWeb ? "Hide web results" : "Web results"}
          </Button>
        ) : (
          <Button
            variant="ghost"
            size="sm"
            className="text-muted-foreground hover:text-foreground h-8 gap-1.5 px-2.5"
            disabled={web.isPending}
            onClick={() => web.mutate()}
          >
            {web.isPending ? <Loader2 className="size-4 animate-spin" /> : <Globe className="size-4" />} Search the web
          </Button>
        )}

        {steps.length > 0 && (
          <Button
            variant="ghost"
            size="sm"
            className="text-muted-foreground hover:text-foreground h-8 gap-1 px-2.5"
            aria-expanded={showSteps}
            onClick={() => setShowSteps((v) => !v)}
          >
            {showSteps ? "Hide steps" : "Show steps"}
            <ChevronDown className={cn("size-4 transition-transform duration-200", showSteps && "rotate-180")} />
          </Button>
        )}
      </div>

      <AnimatePresence initial={false}>
        {commenting && (
          <Reveal key="comment">
            <div className="bg-card shadow-card mt-2 rounded-xl border p-3">
              <label htmlFor={`fb-${message.id}`} className="text-sm font-medium">
                What was wrong? <span className="text-muted-foreground font-normal">(optional)</span>
              </label>
              <Textarea
                id={`fb-${message.id}`}
                autoFocus
                value={comment}
                maxLength={2000}
                onChange={(e) => setComment(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) sendComment();
                  if (e.key === "Escape") setCommenting(false);
                }}
                placeholder="e.g. wrong page, missing a point, not what I asked…"
                className="mt-2 min-h-20 resize-none"
              />
              <div className="mt-2 flex justify-end gap-2">
                <Button variant="ghost" size="sm" onClick={() => setCommenting(false)}>
                  Skip
                </Button>
                <Button size="sm" onClick={sendComment} disabled={!comment.trim()}>
                  Send
                </Button>
              </div>
            </div>
          </Reveal>
        )}

        {showSteps && (
          <Reveal key="steps">
            <div className="bg-muted/40 mt-2 rounded-xl border px-4 py-3">
              <StepTimeline steps={steps.map((s) => ({ ...s, status: "done" as const }))} />
            </div>
          </Reveal>
        )}

        {showWeb && (
          <Reveal key="web">
            <WebResultsBox results={results ?? null} loading={web.isPending} error={webError} onRetry={() => web.mutate()} />
          </Reveal>
        )}
      </AnimatePresence>
    </div>
  );
}

function Reveal({ children }: { children: ReactNode }) {
  return (
    <motion.div
      initial={{ opacity: 0, height: 0 }}
      animate={{ opacity: 1, height: "auto" }}
      exit={{ opacity: 0, height: 0 }}
      transition={{ duration: 0.3, ease }}
      className="overflow-hidden"
    >
      {children}
    </motion.div>
  );
}

function WebResultsBox({
  results,
  loading,
  error,
  onRetry,
}: {
  results: WebSearch | null;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
}) {
  return (
    <section
      aria-label="Web results"
      className="mt-2 rounded-xl border border-dashed border-dhingra/50 bg-dhingra-soft/35 px-4 py-3"
    >
      <header className="text-dhingra-fg flex items-center gap-2 text-xs font-semibold tracking-wide uppercase">
        <TriangleAlert className="size-3.5" />
        From the web — not from your textbooks
      </header>

      {loading && (
        <ul className="mt-3 space-y-3" aria-label="Searching the web">
          {[0, 1, 2].map((i) => (
            <li key={i} className="space-y-1.5">
              <div className="bg-foreground/10 h-3.5 w-2/3 animate-pulse rounded" />
              <div className="bg-foreground/5 h-3 w-full animate-pulse rounded" />
            </li>
          ))}
        </ul>
      )}

      {!loading && error && (
        <div className="mt-2 text-sm">
          <p>{error}</p>
          <Button variant="outline" size="sm" className="mt-2" onClick={onRetry}>
            Try again
          </Button>
        </div>
      )}

      {!loading && !error && results && results.results.length === 0 && (
        <p className="text-muted-foreground mt-2 text-sm">No results from trusted medical sites.</p>
      )}

      {!loading && !error && results && results.results.length > 0 && (
        <ol className="mt-2 divide-y divide-dhingra/20">
          {results.results.slice(0, 5).map((r, i) => (
            <motion.li
              key={r.url}
              initial={{ opacity: 0, y: 4 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: i * 0.05, duration: 0.3, ease }}
              className="py-2.5"
            >
              <a
                href={r.url}
                target="_blank"
                rel="noopener noreferrer"
                className="group/link focus-visible:ring-ring -mx-1 block rounded-md px-1 outline-none focus-visible:ring-2"
              >
                <span className="text-muted-foreground block text-xs">{r.site}</span>
                <span className="text-primary inline-flex items-center gap-1 text-sm font-medium [overflow-wrap:anywhere] group-hover/link:underline group-hover/link:underline-offset-4">
                  {r.title}
                  <ExternalLink className="size-3 shrink-0 opacity-60" />
                </span>
                <span className="text-foreground/80 mt-0.5 line-clamp-2 block text-sm">{r.snippet}</span>
              </a>
            </motion.li>
          ))}
        </ol>
      )}
    </section>
  );
}
