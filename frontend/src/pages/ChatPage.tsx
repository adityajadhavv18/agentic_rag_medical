/**
 * Centre column.
 *   /chat                   new chat: empty state + composer. Sending = create the conversation, open it, ask.
 *   /chat/:conversationId   the thread: saved messages + the live run (thinking card / error card) + composer.
 */
import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { AnimatePresence, motion } from "motion/react";
import { ArrowDown, MessageSquareOff, RotateCw } from "lucide-react";
import { toast } from "sonner";
import * as api from "@/api";
import { AssistantMessage } from "@/components/chat/AssistantMessage";
import { Composer } from "@/components/chat/Composer";
import { EmptyState } from "@/components/chat/EmptyState";
import { UserBubble } from "@/components/chat/MessageShell";
import { ErrorCard, FinishingCard, ThinkingCard } from "@/components/chat/StatusCards";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { getDraft, NEW_CHAT_KEY, setDraft } from "@/lib/drafts";
import { isMoreDetailRequest, MORE_DETAIL_TEXT } from "@/lib/more-detail";
import { clearRun, retryRun, startMessage, stopRun, titleFrom, useRun } from "@/lib/runs";
import type { Conversation, ConversationDetail } from "@/types";

export default function ChatPage() {
  const { conversationId } = useParams();
  return conversationId ? <ConversationView key={conversationId} id={conversationId} /> : <NewChat />;
}

// ---------- new chat ----------

function NewChat() {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const [creating, setCreating] = useState(false);

  async function send(text: string) {
    if (creating) return;
    setCreating(true);
    try {
      const conv = await api.createConversation();
      qc.setQueryData<ConversationDetail>(["conversation", conv.id], {
        conversation: conv,
        messages: [],
        busy: false,
        awaiting_clarify: false,
      });
      // Show it in the sidebar right away, titled like the server will title it.
      qc.setQueryData<Conversation[]>(["conversations"], (list) => [
        { ...conv, title: titleFrom(text) },
        ...(list ?? []).filter((c) => c.id !== conv.id),
      ]);
      setDraft(NEW_CHAT_KEY, "");
      startMessage(qc, conv.id, text);
      navigate(`/chat/${conv.id}`);
    } catch (err) {
      setDraft(NEW_CHAT_KEY, text);
      toast.error(err instanceof api.ApiError ? err.detail : "Couldn't start a new chat. Please try again.");
      setCreating(false);
    }
  }

  return (
    <div className="flex h-full flex-col">
      <div className="min-h-0 flex-1 overflow-y-auto">
        <EmptyState onAsk={send} disabled={creating} />
      </div>
      <div className="shrink-0 pb-[env(safe-area-inset-bottom)]">
        <Composer draftKey={NEW_CHAT_KEY} working={creating} locked={false} onSend={send} />
      </div>
    </div>
  );
}

// ---------- a conversation ----------

const NEAR_BOTTOM_PX = 96;

function ConversationView({ id }: { id: string }) {
  const qc = useQueryClient();
  const run = useRun(id);
  const hasRun = !!run;

  const detail = useQuery({
    queryKey: ["conversation", id],
    queryFn: () => api.getConversation(id),
    // Reloaded mid-answer: the server is still working. Check every 3 s until it's done.
    refetchInterval: (q) => (q.state.data?.busy && !hasRun ? 3000 : false),
  });

  const scrollRef = useRef<HTMLDivElement>(null);
  const contentRef = useRef<HTMLDivElement>(null);
  /**
   * Follow mode: while on, the view stays pinned to the newest content as it grows (the answer streaming in,
   * then its sources and buttons). It turns off ONLY when the reader scrolls up themselves, and back on when
   * they return to the bottom or press "jump to latest". (Checking "am I near the bottom?" on every scroll event
   * isn't enough: growing content and our own scrolling make that check fail mid-stream, and following stops.)
   */
  const followRef = useRef(true);
  const lastTopRef = useRef(0);
  const [atBottom, setAtBottom] = useState(true);
  const initialCount = useRef<number | null>(null);

  const data = detail.data;
  if (data && initialCount.current === null) initialCount.current = data.messages.length;

  const pinToBottom = useCallback((smooth = false) => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollTo({ top: el.scrollHeight, behavior: smooth ? "smooth" : "auto" });
    lastTopRef.current = el.scrollTop;
  }, []);

  // Open at the newest message, without animation.
  useLayoutEffect(() => {
    if (data) pinToBottom();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [!!data]);

  // Content grew (streamed text, a new card, sources appearing): follow it if in follow mode.
  useEffect(() => {
    const content = contentRef.current;
    if (!content) return;
    const ro = new ResizeObserver(() => {
      if (followRef.current) pinToBottom();
    });
    ro.observe(content);
    return () => ro.disconnect();
  }, [!!data, pinToBottom]); // eslint-disable-line react-hooks/exhaustive-deps

  // A new question always brings the view down and turns following on.
  useEffect(() => {
    if (!run?.startedAt) return;
    followRef.current = true;
    setAtBottom(true);
    pinToBottom(true);
  }, [run?.startedAt, pinToBottom]);

  // When did the READER last scroll (wheel, trackpad, touch, scrollbar, keyboard)? Only a scroll they made may
  // switch following off; any other movement (e.g. Safari "revealing" a focused box) is undone.
  const userScrollAt = useRef(0);
  const markUserScroll = useCallback(() => {
    userScrollAt.current = Date.now();
  }, []);
  useEffect(() => {
    const keys = new Set(["ArrowUp", "ArrowDown", "PageUp", "PageDown", "Home", "End", " "]);
    const onKey = (e: KeyboardEvent) => {
      if (keys.has(e.key) && !(e.target as HTMLElement).closest("textarea, input")) markUserScroll();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [markUserScroll]);

  function onScroll() {
    const el = scrollRef.current;
    if (!el) return;
    const near = el.scrollHeight - el.scrollTop - el.clientHeight < NEAR_BOTTOM_PX;
    const movedUp = el.scrollTop < lastTopRef.current - 2; // growth below never moves scrollTop up
    const byReader = Date.now() - userScrollAt.current < 1000;
    if (movedUp && !near) {
      if (byReader) followRef.current = false;
      else if (followRef.current) {
        pinToBottom(); // not the reader: put the view back where it was following
        return;
      }
    } else if (near) followRef.current = true;
    lastTopRef.current = el.scrollTop;
    if (near !== atBottom) setAtBottom(near);
  }

  function jumpToLatest() {
    followRef.current = true;
    setAtBottom(true);
    pinToBottom(true);
  }

  if (detail.isPending) return <ThreadSkeleton />;
  if (detail.isError || !data) {
    const notFound = detail.error instanceof api.ApiError && detail.error.status === 404;
    return <ThreadError notFound={notFound} onRetry={() => detail.refetch()} />;
  }

  const { messages, busy, awaiting_clarify } = data;
  const running = run?.status === "running";
  const working = running || (busy && !run);
  const locked = awaiting_clarify && !running;
  const first = initialCount.current ?? 0;

  // One flat, index-keyed list so the optimistic question bubble becomes the saved one without re-animating.
  // "More detail" goes only under the newest message, when it's a real answer that wasn't itself a
  // "more detail" reply, and only while nothing is running or waiting (no loops; see lib/more-detail.ts).
  const lastIndex = messages.length - 1;
  const offerMoreDetail =
    !run &&
    !working &&
    !locked &&
    messages[lastIndex]?.turn?.kind === "answer" &&
    !isMoreDetailRequest(messages[lastIndex - 1]?.text);
  const askMoreDetail = () => startMessage(qc, id, MORE_DETAIL_TEXT);

  const items: ReactNode[] = messages.map((m, i) =>
    m.role === "user" ? (
      <UserBubble key={i} text={m.text ?? ""} animate={i >= first} />
    ) : (
      <AssistantMessage
        key={i}
        message={m}
        conversationId={id}
        run={run}
        animate={i >= first}
        onMoreDetail={offerMoreDetail && i === lastIndex ? askMoreDetail : undefined}
      />
    ),
  );
  const last = messages.at(-1);
  if (run?.kind === "message" && !(last?.role === "user" && last.text === run.text)) {
    items.push(<UserBubble key={messages.length} text={run.text} />);
  }
  if (run && running) items.push(<ThinkingCard key="thinking" run={run} />);
  if (run?.status === "error") {
    items.push(
      <ErrorCard
        key="error"
        message={run.error ?? "Something went wrong while answering. Please try again."}
        onRetry={() => retryRun(qc, run)}
        onDismiss={() => {
          if (run.kind === "message" && !getDraft(id)) setDraft(id, run.text);
          clearRun(id);
        }}
      />,
    );
  }
  if (busy && !run) items.push(<FinishingCard key="finishing" />);

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: 0.25 }}
      className="relative flex h-full flex-col"
    >
      <div
        ref={scrollRef}
        onScroll={onScroll}
        onWheel={markUserScroll}
        onTouchMove={markUserScroll}
        onPointerDown={markUserScroll}
        className="min-h-0 flex-1 overflow-y-auto overscroll-contain"
      >
        <div
          ref={contentRef}
          role="log"
          aria-label="Conversation"
          aria-live="polite"
          aria-relevant="additions"
          className="max-w-chat mx-auto flex flex-col gap-6 px-3 pt-5 pb-10 sm:gap-7 sm:px-4 sm:pt-8"
        >
          {items}
        </div>
      </div>

      <div className="relative shrink-0 pb-[env(safe-area-inset-bottom)]">
        <div aria-hidden className="from-background pointer-events-none absolute inset-x-0 -top-8 h-8 bg-gradient-to-t" />
        <AnimatePresence>
          {!atBottom && (
            <motion.button
              type="button"
              onClick={jumpToLatest}
              aria-label="Jump to the latest message"
              initial={{ opacity: 0, y: 8, scale: 0.9 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 8, scale: 0.9 }}
              transition={{ duration: 0.2 }}
              className="bg-card text-foreground hover:bg-accent focus-visible:ring-ring/50 absolute -top-12 left-1/2 z-10 grid size-9 -translate-x-1/2 place-items-center rounded-full border shadow-md outline-none focus-visible:ring-[3px]"
            >
              <ArrowDown className="size-4" />
            </motion.button>
          )}
        </AnimatePresence>
        <Composer
          draftKey={id}
          working={working}
          locked={locked}
          onSend={(text) => startMessage(qc, id, text)}
          onStop={running ? () => stopRun(id) : undefined}
        />
      </div>
    </motion.div>
  );
}

function ThreadSkeleton() {
  return (
    <div className="max-w-chat mx-auto flex flex-col gap-7 px-4 pt-8" aria-label="Loading chat">
      <Skeleton className="ml-auto h-11 w-3/5 rounded-2xl" />
      <div className="flex gap-4">
        <Skeleton className="size-8 shrink-0 rounded-lg" />
        <div className="flex-1 space-y-2.5">
          <Skeleton className="h-4 w-full" />
          <Skeleton className="h-4 w-11/12" />
          <Skeleton className="h-4 w-4/6" />
        </div>
      </div>
    </div>
  );
}

function ThreadError({ notFound, onRetry }: { notFound: boolean; onRetry: () => void }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      className="max-w-chat mx-auto flex flex-col items-center px-4 py-24 text-center"
    >
      <span className="bg-muted text-muted-foreground grid size-12 place-items-center rounded-2xl">
        <MessageSquareOff className="size-5" />
      </span>
      <p className="mt-4 font-medium">{notFound ? "This chat doesn't exist any more" : "Couldn't load this chat"}</p>
      <p className="text-muted-foreground mt-1 text-sm">
        {notFound ? "It may have been deleted." : "Check your connection and try again."}
      </p>
      <div className="mt-5 flex gap-2">
        {!notFound && (
          <Button variant="outline" onClick={onRetry}>
            <RotateCw /> Try again
          </Button>
        )}
        <Button asChild>
          <Link to="/chat">Start a new chat</Link>
        </Button>
      </div>
    </motion.div>
  );
}
