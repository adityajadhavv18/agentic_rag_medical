// One assistant turn: answer / idk / clarify / refusal / greeting.
import { useCallback, useState } from "react";
import { CornerDownRight, Info, ShieldAlert, Sparkles } from "lucide-react";
import { AnswerMarkdown, SourcesRow } from "@/components/chat/Citations";
import { ClarifyCard } from "@/components/chat/ClarifyCard";
import { MessageActions } from "@/components/chat/MessageActions";
import { AssistantShell, TurnCard } from "@/components/chat/MessageShell";
import { citationLabel } from "@/lib/format";
import { usePdfPanel } from "@/lib/pdf-panel";
import type { Run } from "@/lib/runs";
import type { AnswerTurn, Citation, Message } from "@/types";

export function AssistantMessage({
  message,
  conversationId,
  run,
  animate,
  onMoreDetail,
}: {
  message: Message;
  conversationId: string;
  run: Run | undefined;
  animate: boolean;
  /** Show "More detail" under this answer (ChatPage decides when). */
  onMoreDetail?: () => void;
}) {
  const turn = message.turn;
  if (!turn) return null;

  switch (turn.kind) {
    case "answer":
      return (
        <AnswerCard
          message={message}
          turn={turn}
          conversationId={conversationId}
          animate={animate}
          onMoreDetail={onMoreDetail}
        />
      );

    case "idk":
      return (
        <AssistantShell animate={animate} label="Not found in the textbooks">
          <TurnCard className="bg-muted/45 shadow-none">
            <div className="flex items-start gap-3">
              <Info className="text-muted-foreground mt-1 size-4.5 shrink-0" />
              <p className="text-answer text-foreground/85 font-serif">{turn.text}</p>
            </div>
          </TurnCard>
          <MessageActions message={message} conversationId={conversationId} copyText={turn.text} />
        </AssistantShell>
      );

    case "refusal":
      return (
        <AssistantShell animate={animate} label="Outside the textbooks">
          <TurnCard className="bg-muted/45 shadow-none">
            <div className="flex items-start gap-3">
              <ShieldAlert className="text-muted-foreground mt-1 size-4.5 shrink-0" />
              <p className="text-answer text-foreground/85 font-serif">{turn.text}</p>
            </div>
          </TurnCard>
        </AssistantShell>
      );

    case "greeting":
      return (
        <AssistantShell animate={animate} label="Greeting">
          <TurnCard>
            <div className="flex items-start gap-3">
              <Sparkles className="text-primary mt-1 size-4.5 shrink-0" />
              <p className="text-answer font-serif">{turn.text}</p>
            </div>
          </TurnCard>
        </AssistantShell>
      );

    case "clarify":
      return (
        <ClarifyCard message={message} turn={turn} conversationId={conversationId} run={run} animate={animate} />
      );
  }
}

function AnswerCard({
  message,
  turn,
  conversationId,
  animate,
  onMoreDetail,
}: {
  message: Message;
  turn: AnswerTurn;
  conversationId: string;
  animate: boolean;
  onMoreDetail?: () => void;
}) {
  const pdf = usePdfPanel();
  const [flash, setFlash] = useState<{ n: number; key: number } | null>(null);
  const idPrefix = `m-${message.id}`;

  // Marker click: highlight its chip (and bring it into view), then open the book at that page.
  const onMarker = useCallback(
    (c: Citation) => {
      setFlash((f) => ({ n: c.n, key: (f?.key ?? 0) + 1 }));
      document.getElementById(`${idPrefix}-src-${c.n}`)?.scrollIntoView({ block: "nearest", behavior: "smooth" });
      pdf.open(c);
    },
    [idPrefix, pdf],
  );

  const copyText =
    turn.text.replace(/\[(\d{1,3})\]/g, "").replace(/[ \t]+\n/g, "\n").trim() +
    (turn.citations.length ? "\n\nSources:\n" + turn.citations.map(citationLabel).join("\n") : "");

  return (
    <AssistantShell animate={animate} label="Answer">
      {turn.rewritten_question && (
        <p className="text-muted-foreground mb-1.5 flex items-center gap-1.5 text-sm">
          <CornerDownRight className="size-3.5 shrink-0" />
          <span className="min-w-0 truncate">
            Answering: <span className="text-foreground/80 italic">{turn.rewritten_question}</span>
          </span>
        </p>
      )}
      <TurnCard>
        <AnswerMarkdown text={turn.text} citations={turn.citations} onMarker={onMarker} />
        <SourcesRow citations={turn.citations} flash={flash} onOpen={pdf.open} idPrefix={idPrefix} />
      </TurnCard>
      <MessageActions message={message} conversationId={conversationId} copyText={copyText} onMoreDetail={onMoreDetail} />
    </AssistantShell>
  );
}
