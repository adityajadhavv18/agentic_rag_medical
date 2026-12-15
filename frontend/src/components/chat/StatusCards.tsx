// Cards for a run in progress, a failed run, and a run still finishing on the server after a reload.
import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { AlertCircle, Loader2, RotateCw, Server, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { AssistantShell, TurnCard } from "@/components/chat/MessageShell";
import { StepTimeline } from "@/components/chat/StepTimeline";
import type { Run } from "@/lib/runs";

/** No step/final/error event for this long -> the GPU is probably booting (pings don't count). */
const WAKING_AFTER_MS = 8000;

function useTick(ms: number) {
  const [, setN] = useState(0);
  useEffect(() => {
    const t = setInterval(() => setN((n) => n + 1), ms);
    return () => clearInterval(t);
  }, [ms]);
}

export function ThinkingCard({ run }: { run: Run }) {
  useTick(500);
  const now = Date.now();
  const elapsed = Math.max(0, Math.floor((now - run.startedAt) / 1000));
  const waking = now - run.lastEventAt >= WAKING_AFTER_MS;

  return (
    <AssistantShell label="Working on your question">
      <TurnCard className="py-3.5">
        <div className="mb-3 flex items-center gap-2" aria-live="polite">
          <span className="text-shimmer text-sm font-medium">
            {run.kind === "clarify" ? "Working on your choices" : "Working on it"}
          </span>
          <span className="text-muted-foreground ml-auto text-xs tabular-nums" aria-hidden>
            {elapsed}s
          </span>
        </div>

        {run.steps.length > 0 ? (
          <StepTimeline steps={run.steps} />
        ) : (
          <div className="text-muted-foreground flex items-center gap-2 text-sm">
            <Loader2 className="size-4 animate-spin" /> Connecting…
          </div>
        )}

        <AnimatePresence>
          {waking && (
            <motion.div
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: "auto" }}
              exit={{ opacity: 0, height: 0 }}
              transition={{ duration: 0.35, ease: [0.22, 1, 0.36, 1] }}
              className="overflow-hidden"
            >
              <p
                role="status"
                className="bg-accent text-accent-foreground mt-3 flex items-start gap-2.5 rounded-lg px-3 py-2.5 text-sm"
              >
                <Server className="mt-0.5 size-4 shrink-0" />
                <span>
                  Waking up the server, this can take a minute or two…
                  <span className="text-accent-foreground/75 block text-xs">
                    Only the first question of a session is this slow.
                  </span>
                </span>
              </p>
            </motion.div>
          )}
        </AnimatePresence>
      </TurnCard>
    </AssistantShell>
  );
}

export function ErrorCard({ message, onRetry, onDismiss }: { message: string; onRetry: () => void; onDismiss: () => void }) {
  return (
    <AssistantShell label="Error">
      <div
        role="alert"
        className="border-destructive/45 bg-destructive/[0.04] flex items-start gap-3 rounded-xl border px-5 py-4"
      >
        <AlertCircle className="text-destructive mt-0.5 size-5 shrink-0" />
        <div className="min-w-0 flex-1">
          <p className="text-answer">{message}</p>
          <Button variant="outline" size="sm" className="mt-3" onClick={onRetry}>
            <RotateCw /> Try again
          </Button>
        </div>
        <Button variant="ghost" size="icon" className="-mt-1 -mr-2 size-8" aria-label="Dismiss" onClick={onDismiss}>
          <X />
        </Button>
      </div>
    </AssistantShell>
  );
}

export function FinishingCard() {
  return (
    <AssistantShell label="Finishing up">
      <TurnCard className="flex items-center gap-2.5 py-3.5">
        <Loader2 className="text-primary size-4 animate-spin" />
        <span className="text-shimmer text-sm font-medium">Finishing up…</span>
      </TurnCard>
    </AssistantShell>
  );
}
