/**
 * Thought of the day: the card (the quote, "— author" below it, a close button) and the 💡 button in the
 * top bar that brings it back after it's been closed.
 */
import { AnimatePresence, motion } from "motion/react";
import { Lightbulb, Quote as QuoteIcon, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useQuote } from "@/lib/startup";
import { cn } from "@/lib/utils";

export function QuoteCard() {
  const { quote, visible, hide } = useQuote();
  return (
    <AnimatePresence>
      {visible && quote && (
        <motion.div
          key="quote"
          id="thought-of-the-day"
          initial={{ opacity: 0, height: 0 }}
          animate={{ opacity: 1, height: "auto" }}
          exit={{ opacity: 0, height: 0 }}
          transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
          className="shrink-0 overflow-hidden"
        >
          <div className="max-w-chat mx-auto px-3 pt-3 sm:px-4">
            <figure
              aria-label="Thought of the day"
              className="from-accent/70 to-card relative flex gap-3 rounded-xl border bg-gradient-to-br px-4 py-3 pr-11"
            >
              <QuoteIcon className="text-primary/60 mt-0.5 size-4 shrink-0 -scale-x-100" aria-hidden />
              <div className="min-w-0">
                <blockquote className="font-display text-[1.1rem] leading-relaxed italic">{quote.quote}</blockquote>
                <figcaption className="text-muted-foreground mt-1 text-sm">— {quote.author}</figcaption>
              </div>
              <button
                type="button"
                onClick={hide}
                aria-label="Close thought of the day"
                className="text-muted-foreground hover:text-foreground hover:bg-background/70 focus-visible:ring-ring/50 absolute top-2 right-2 grid size-7 place-items-center rounded-md outline-none transition-colors focus-visible:ring-[3px]"
              >
                <X className="size-4" />
              </button>
            </figure>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}

/** Top-bar button: shows / hides the thought of the day. Glows while the card is open. */
export function QuoteButton() {
  const { quote, visible, toggle } = useQuote();
  if (!quote) return null; // nothing received yet
  const label = visible ? "Hide thought of the day" : "Thought of the day";
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button
          variant="ghost"
          size="icon"
          aria-label={label}
          aria-pressed={visible}
          aria-controls="thought-of-the-day"
          onClick={toggle}
          className={cn(
            "text-muted-foreground hover:text-foreground relative size-9",
            visible && "text-dhingra-fg hover:text-dhingra-fg bg-dhingra-soft/60 hover:bg-dhingra-soft",
          )}
        >
          <motion.span
            animate={visible ? { rotate: [0, -12, 10, -6, 0], scale: [1, 1.12, 1] } : { rotate: 0, scale: 1 }}
            transition={{ duration: 0.6, ease: [0.22, 1, 0.36, 1] }}
            className="grid place-items-center"
          >
            <Lightbulb className={cn("size-[1.1rem] transition-[fill] duration-300", visible && "fill-current/25")} />
          </motion.span>
          {visible && (
            <span
              aria-hidden
              className="bg-dhingra/30 pointer-events-none absolute inset-1 -z-10 rounded-full blur-md"
            />
          )}
        </Button>
      </TooltipTrigger>
      <TooltipContent side="bottom">{label}</TooltipContent>
    </Tooltip>
  );
}
