/**
 * "Help me understand your question": 1-3 questions, each with 2-4 options + "Other" (multi-select).
 * Ticking "Other" shows a text box (required) and means "none of these": it clears and locks that question's
 * offered options, so only the typed answer is sent. "Continue" stays disabled until every question has a pick.
 * After submitting, the card turns read-only and shows the picks; the answer streams in below it.
 */
import { useId, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { AnimatePresence, motion } from "motion/react";
import { ArrowRight, Check, Loader2, MessageCircleQuestion } from "lucide-react";
import { AssistantShell, TurnCard } from "@/components/chat/MessageShell";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { startClarify, type Run } from "@/lib/runs";
import { cn } from "@/lib/utils";
import type { ClarifyAnswer, ClarifyQuestion, ClarifyTurn, Message } from "@/types";

const OTHER = "Other";
const ease = [0.22, 1, 0.36, 1] as const;

export function ClarifyCard({
  message,
  turn,
  conversationId,
  run,
  animate,
}: {
  message: Message;
  turn: ClarifyTurn;
  conversationId: string;
  /** The conversation's current run, if any. */
  run: Run | undefined;
  animate: boolean;
}) {
  const qc = useQueryClient();
  const [picks, setPicks] = useState<Record<number, string[]>>({});
  const [others, setOthers] = useState<Record<number, string>>({});

  const myRun = run?.kind === "clarify" && run.cardId === message.id ? run : undefined;
  const submitting = myRun?.status === "running";
  const saved = message.clarify_answers;
  const expired = Array.isArray(saved) && saved.length === 0;
  const shownAnswers: ClarifyAnswer[] | null =
    submitting && myRun ? myRun.answers : saved && saved.length ? saved : null;
  const readOnly = !!shownAnswers || expired;
  const busyElsewhere = run?.status === "running" && !submitting;

  const valid = turn.questions.every((q) => {
    const sel = picks[q.id] ?? [];
    return sel.length > 0 && (!sel.includes(OTHER) || (others[q.id] ?? "").trim().length > 0);
  });

  function toggle(q: ClarifyQuestion, option: string, on: boolean) {
    setPicks((p) => {
      const cur = p[q.id] ?? [];
      // "Other" means "none of these": ticking it clears the offered options (they're locked while it's on),
      // so only the typed answer goes ahead. Unticking it unlocks them again.
      if (option === OTHER) return { ...p, [q.id]: on ? [OTHER] : [] };
      if (cur.includes(OTHER)) return p; // locked while "Other" is ticked
      // keep the options in the order they were offered
      const next = q.options.filter((o) => (o === option ? on : cur.includes(o)));
      return { ...p, [q.id]: next };
    });
  }

  function submit() {
    if (!valid || readOnly) return;
    const answers: ClarifyAnswer[] = turn.questions.map((q) => {
      const selected = picks[q.id] ?? [];
      return { question_id: q.id, selected, other: selected.includes(OTHER) ? (others[q.id] ?? "").trim() : null };
    });
    startClarify(qc, conversationId, message.id, answers);
  }

  return (
    <AssistantShell animate={animate} label="Clarifying questions">
      <TurnCard className={cn("transition-colors", !readOnly && "border-primary/30 ring-primary/10 ring-4")}>
        <header className="flex items-center gap-2.5">
          <span className="bg-primary/10 text-primary grid size-7 place-items-center rounded-full">
            <MessageCircleQuestion className="size-4" />
          </span>
          <h3 className="font-display text-[1.08rem] font-semibold">Help me understand your question</h3>
        </header>
        {!readOnly && (
          <p className="text-muted-foreground mt-1.5 text-sm">Pick one or more for each question, then continue.</p>
        )}

        <form
          className="mt-4 space-y-5"
          onSubmit={(e) => {
            e.preventDefault();
            submit();
          }}
        >
          {turn.questions.map((q, qi) => (
            <QuestionBlock
              key={q.id}
              index={qi + 1}
              total={turn.questions.length}
              question={q}
              readOnly={readOnly}
              selected={readOnly ? (shownAnswers?.find((a) => a.question_id === q.id)?.selected ?? []) : (picks[q.id] ?? [])}
              other={readOnly ? (shownAnswers?.find((a) => a.question_id === q.id)?.other ?? "") : (others[q.id] ?? "")}
              onToggle={(o, on) => toggle(q, o, on)}
              onOther={(text) => setOthers((s) => ({ ...s, [q.id]: text }))}
            />
          ))}

          {expired && (
            <p className="text-muted-foreground text-sm">These questions have expired. Start a new chat to ask again.</p>
          )}

          {!expired && (!saved || submitting) && (
            <div className="flex flex-wrap items-center justify-end gap-x-3 gap-y-2 pt-1">
              {!valid && !readOnly && (
                <span className="text-muted-foreground text-xs">Answer every question to continue</span>
              )}
              <Button type="submit" disabled={!valid || readOnly || busyElsewhere} className="min-w-32">
                {submitting ? (
                  <>
                    <Loader2 className="animate-spin" /> Continuing…
                  </>
                ) : (
                  <>
                    Continue <ArrowRight />
                  </>
                )}
              </Button>
            </div>
          )}
        </form>
      </TurnCard>
    </AssistantShell>
  );
}

function QuestionBlock({
  index,
  total,
  question,
  readOnly,
  selected,
  other,
  onToggle,
  onOther,
}: {
  index: number;
  total: number;
  question: ClarifyQuestion;
  readOnly: boolean;
  selected: string[];
  other: string;
  onToggle: (option: string, on: boolean) => void;
  onOther: (text: string) => void;
}) {
  const uid = useId();
  const otherOn = selected.includes(OTHER);
  return (
    <fieldset>
      <legend className="mb-2.5 text-sm font-medium">
        {total > 1 && <span className="text-muted-foreground mr-1.5 tabular-nums">{index}.</span>}
        {question.question}
      </legend>
      <div className="grid gap-2 @md:grid-cols-2">
        {question.options.map((o) => {
          const on = selected.includes(o);
          const id = `${uid}-${o}`;
          if (readOnly) {
            return (
              <div
                key={o}
                className={cn(
                  "flex items-center gap-2.5 rounded-lg border px-3 py-2 text-sm",
                  on ? "border-primary/40 bg-primary/[0.06] font-medium" : "text-muted-foreground/70 border-dashed",
                )}
              >
                <span
                  className={cn(
                    "grid size-4 shrink-0 place-items-center rounded-[4px] border",
                    on ? "bg-primary border-primary text-primary-foreground" : "border-border",
                  )}
                  aria-hidden
                >
                  {on && <Check className="size-3" strokeWidth={3} />}
                </span>
                <span className="min-w-0">
                  {o === OTHER && on && other ? <>Other: <span className="font-normal">“{other}”</span></> : o}
                </span>
                <span className="sr-only">{on ? "(chosen)" : "(not chosen)"}</span>
              </div>
            );
          }
          // While "Other" is ticked, the offered options are locked (greyed out, can't be ticked).
          const locked = otherOn && o !== OTHER;
          return (
            <label
              key={o}
              htmlFor={id}
              aria-disabled={locked || undefined}
              title={locked ? "Untick “Other” to choose this" : undefined}
              className={cn(
                "flex items-center gap-2.5 rounded-lg border px-3 py-2 text-sm transition-[background-color,border-color,box-shadow,transform,opacity] duration-150",
                "has-[:focus-visible]:ring-ring/50 has-[:focus-visible]:ring-[3px]",
                locked
                  ? "cursor-not-allowed border-dashed opacity-45"
                  : "hover:border-primary/40 hover:bg-accent/60 active:scale-[0.99]",
                on && "border-primary/50 bg-primary/[0.06] shadow-sm",
              )}
            >
              <Checkbox id={id} checked={on} disabled={locked} onCheckedChange={(v) => onToggle(o, v === true)} />
              <span className={cn(on && "font-medium")}>{o}</span>
            </label>
          );
        })}
      </div>
      <AnimatePresence initial={false}>
        {!readOnly && otherOn && (
          <motion.div
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: "auto" }}
            exit={{ opacity: 0, height: 0 }}
            transition={{ duration: 0.25, ease }}
            className="overflow-hidden"
          >
            <Input
              autoFocus
              value={other}
              maxLength={500}
              onChange={(e) => onOther(e.target.value)}
              placeholder="Type your answer"
              aria-label={`Your answer for “Other”: ${question.question}`}
              aria-required
              className="mt-2"
            />
          </motion.div>
        )}
      </AnimatePresence>
    </fieldset>
  );
}
