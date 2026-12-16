/**
 * The question box. Grows with the text; Enter sends, Shift+Enter adds a line, Esc stops a running answer.
 * While the assistant works the send button becomes Stop. While a clarify card waits, it's locked with a hint.
 */
import { useEffect, useLayoutEffect, useRef, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { AnimatePresence, motion } from "motion/react";
import { ArrowUp, Lock, Square } from "lucide-react";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useDraft } from "@/lib/drafts";
import { cn } from "@/lib/utils";

const MAX_CHARS = 4000;
const MAX_HEIGHT = 224;

/** Placeholder that fits on ONE line for the box's current width (never wraps, however narrow the column gets). */
function placeholderFor(width: number): string {
  if (width >= 520) return "Ask about Park's PSM, Khurana, Dhingra or Bardale…";
  if (width >= 340) return "Ask about your four textbooks…";
  return "Ask a question…";
}

export function Composer({
  draftKey,
  working,
  locked,
  onSend,
  onStop,
  autoFocus = true,
}: {
  /** Conversation id, or "new" on the new-chat page. */
  draftKey: string;
  /** The assistant is answering (or the chat is being created). */
  working: boolean;
  /** A clarify card is waiting for answers. */
  locked: boolean;
  onSend: (text: string) => void;
  onStop?: () => void;
  autoFocus?: boolean;
}) {
  const [text, setText] = useDraft(draftKey);
  const ref = useRef<HTMLTextAreaElement>(null);
  const formRef = useRef<HTMLFormElement>(null);
  const [boxWidth, setBoxWidth] = useState(600);

  // Track the box width (it changes with the window AND when the side panels open or resize).
  useEffect(() => {
    const el = formRef.current;
    if (!el) return;
    const ro = new ResizeObserver(([entry]) => setBoxWidth(entry.contentRect.width));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const trimmed = text.trim();
  const tooLong = text.length > MAX_CHARS;
  const canSend = !working && !locked && trimmed.length > 0 && !tooLong;

  // Grow with the content, up to MAX_HEIGHT, then scroll inside.
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, MAX_HEIGHT)}px`;
  }, [text, boxWidth]);

  // Focus on desktop only (on phones it would pop the keyboard up uninvited).
  useEffect(() => {
    // preventScroll: Safari otherwise scrolls the chat back up to "reveal" the box when an answer finishes.
    if (autoFocus && !locked && window.matchMedia("(pointer: fine)").matches) ref.current?.focus({ preventScroll: true });
  }, [autoFocus, locked, draftKey, working]);

  function submit(e?: FormEvent) {
    e?.preventDefault();
    if (!canSend) return;
    onSend(trimmed);
    setText("");
  }

  return (
    <div className="max-w-chat mx-auto w-full px-3 sm:px-4">
      <form
        ref={formRef}
        onSubmit={submit}
        className={cn(
          "bg-card relative rounded-2xl border shadow-[0_2px_12px_-4px_rgb(0_0_0/0.08)] transition-[border-color,box-shadow] duration-200",
          "focus-within:border-ring/60 focus-within:ring-ring/15 focus-within:ring-4",
          locked && "bg-muted/50",
        )}
      >
        <label htmlFor="composer" className="sr-only">
          Ask a question
        </label>
        <textarea
          id="composer"
          ref={ref}
          rows={1}
          value={text}
          disabled={locked}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              submit();
            } else if (e.key === "Escape" && working && onStop) {
              e.preventDefault();
              onStop();
            }
          }}
          placeholder={locked ? "" : placeholderFor(boxWidth)}
          aria-describedby="composer-note"
          className={cn(
            "text-answer placeholder:text-muted-foreground/80 block w-full resize-none bg-transparent py-3.5 pr-14 pl-4 outline-none",
            "placeholder:truncate",
            "disabled:cursor-not-allowed",
          )}
        />

        {locked && (
          <div className="absolute inset-0 flex items-center gap-2 px-4 text-sm">
            <Lock className="text-muted-foreground size-4 shrink-0" />
            <span className="text-muted-foreground">
              {boxWidth >= 420 ? "Answer the questions above to continue, or " : "Answer above, or "}
              <Link to="/chat" className="text-primary font-medium underline-offset-4 hover:underline">
                start a new chat
              </Link>
              .
            </span>
          </div>
        )}

        <div className="absolute right-2.5 bottom-2.5">
          <AnimatePresence mode="popLayout" initial={false}>
            {working ? (
              <motion.span
                key="stop"
                initial={{ scale: 0.6, opacity: 0 }}
                animate={{ scale: 1, opacity: 1 }}
                exit={{ scale: 0.6, opacity: 0 }}
                transition={{ type: "spring", stiffness: 520, damping: 30 }}
                className="block"
              >
                <Tooltip>
                  <TooltipTrigger asChild>
                    <button
                      type="button"
                      onClick={onStop}
                      disabled={!onStop}
                      aria-label="Stop answering"
                      className={cn(
                        "bg-foreground text-background grid size-9 place-items-center rounded-full transition-transform duration-150",
                        "hover:scale-105 focus-visible:ring-ring/50 outline-none focus-visible:ring-[3px] active:scale-95 disabled:opacity-40",
                      )}
                    >
                      <Square className="size-3.5 fill-current" />
                    </button>
                  </TooltipTrigger>
                  <TooltipContent>Stop (Esc)</TooltipContent>
                </Tooltip>
              </motion.span>
            ) : (
              !locked && (
                <motion.span
                  key="send"
                  initial={{ scale: 0.6, opacity: 0 }}
                  animate={{ scale: 1, opacity: 1 }}
                  exit={{ scale: 0.6, opacity: 0 }}
                  transition={{ type: "spring", stiffness: 520, damping: 30 }}
                  className="block"
                >
                  <button
                    type="submit"
                    disabled={!canSend}
                    aria-label="Send"
                    className={cn(
                      "bg-primary text-primary-foreground grid size-9 place-items-center rounded-full shadow-sm transition-[transform,opacity,background-color] duration-150",
                      "hover:scale-105 focus-visible:ring-ring/50 outline-none focus-visible:ring-[3px] active:scale-95",
                      "disabled:bg-muted-foreground/25 disabled:text-background disabled:shadow-none disabled:hover:scale-100",
                    )}
                  >
                    <ArrowUp className="size-4.5" strokeWidth={2.5} />
                  </button>
                </motion.span>
              )
            )}
          </AnimatePresence>
        </div>
      </form>

      <div id="composer-note" className="text-muted-foreground flex items-center justify-center gap-3 px-2 py-2.5 text-center text-[0.7rem] leading-snug sm:text-xs">
        <span>Answers come only from the four textbooks. Always verify with your faculty.</span>
        {text.length > MAX_CHARS - 500 && (
          <span className={cn("shrink-0 tabular-nums", tooLong && "text-destructive font-medium")}>
            {text.length.toLocaleString()} / {MAX_CHARS.toLocaleString()}
          </span>
        )}
      </div>
    </div>
  );
}
