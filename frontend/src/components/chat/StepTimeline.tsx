// Vertical step timeline: spinner while a step runs, a check when it's done (+ detail and time).
import { AnimatePresence, motion } from "motion/react";
import { Check, Loader2 } from "lucide-react";
import { formatMs } from "@/lib/format";
import { cn } from "@/lib/utils";

export interface TimelineStep {
  label: string;
  status: "running" | "done";
  detail?: string | null;
  ms?: number | null;
}

export function StepTimeline({ steps, className }: { steps: TimelineStep[]; className?: string }) {
  return (
    <ol className={cn("relative", className)}>
      <AnimatePresence initial={false}>
        {steps.map((s, i) => {
          const last = i === steps.length - 1;
          return (
            <motion.li
              key={i}
              layout="position"
              initial={{ opacity: 0, x: -6 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ duration: 0.3, ease: [0.22, 1, 0.36, 1] }}
              className="relative flex gap-3 pb-3 last:pb-0"
            >
              {!last && <span aria-hidden className="bg-border absolute top-6 bottom-0 left-[9px] w-px" />}
              <span
                className={cn(
                  "relative z-10 mt-0.5 grid size-[19px] shrink-0 place-items-center rounded-full border transition-colors duration-300",
                  s.status === "done"
                    ? "border-primary bg-primary text-primary-foreground"
                    : "border-primary/40 bg-card text-primary",
                )}
              >
                <AnimatePresence mode="wait" initial={false}>
                  {s.status === "done" ? (
                    <motion.span
                      key="done"
                      initial={{ scale: 0.4, opacity: 0 }}
                      animate={{ scale: 1, opacity: 1 }}
                      transition={{ type: "spring", stiffness: 500, damping: 28 }}
                    >
                      <Check className="size-3" strokeWidth={3} aria-label="done" />
                    </motion.span>
                  ) : (
                    <motion.span key="run" exit={{ opacity: 0 }}>
                      <Loader2 className="size-3 animate-spin" aria-label="in progress" />
                    </motion.span>
                  )}
                </AnimatePresence>
              </span>
              <div className="flex min-w-0 flex-1 flex-wrap items-baseline gap-x-2 text-sm">
                <span className={cn(s.status === "running" ? "text-foreground font-medium" : "text-foreground/90")}>
                  {s.label}
                </span>
                {s.detail && <span className="text-muted-foreground">{s.detail}</span>}
                {s.ms != null && (
                  <span className="text-muted-foreground ml-auto pl-2 text-xs tabular-nums">{formatMs(s.ms)}</span>
                )}
              </div>
            </motion.li>
          );
        })}
      </AnimatePresence>
    </ol>
  );
}
