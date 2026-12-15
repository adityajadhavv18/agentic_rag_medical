/**
 * Left column: "New chat", the conversations grouped Today / Previous 7 days / Older (rename + delete on hover
 * or keyboard focus; delete asks first), and at the bottom the user's email, theme menu and logout.
 */
import { useEffect, useRef, useState } from "react";
import { NavLink, useMatch, useNavigate } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AnimatePresence, LayoutGroup, motion } from "motion/react";
import { Check, LogOut, PanelLeftClose, Pencil, RotateCw, SquarePen, Trash2, X } from "lucide-react";
import { toast } from "sonner";
import * as api from "@/api";
import { AppLogo } from "@/components/AppLogo";
import { ThemeMenu } from "@/components/ThemeMenu";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Skeleton } from "@/components/ui/skeleton";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useAuth } from "@/lib/auth";
import { useRunningIds } from "@/lib/runs";
import { CHAT_GROUPS, chatGroup, relativeTime } from "@/lib/time";
import { cn } from "@/lib/utils";
import type { Conversation } from "@/types";

/** Keyboard shortcut that shows/hides the sidebar (handled in ChatLayout). */
export const SHORTCUT = /Mac|iPhone|iPad/.test(navigator.platform) ? "⌘B" : "Ctrl+B";

/** Chats shown at first, and added each time the end of the list scrolls into view. */
const PAGE_SIZE = 20;

/**
 * The end of the list: loads the next page as soon as it scrolls into view (infinite scroll),
 * and is also a real button, so keyboard and screen-reader users can load more on purpose.
 */
function LoadMore({ remaining, onLoad }: { remaining: number; onLoad: () => void }) {
  const ref = useRef<HTMLButtonElement>(null);
  const onLoadRef = useRef(onLoad);
  onLoadRef.current = onLoad;

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    // root = viewport; the scroll area clips the button, so it only "intersects" when actually visible.
    const io = new IntersectionObserver(([entry]) => entry.isIntersecting && onLoadRef.current(), { threshold: 0.1 });
    io.observe(el);
    return () => io.disconnect();
  }, [remaining]);

  return (
    <button
      ref={ref}
      type="button"
      onClick={onLoad}
      className={cn(
        "text-muted-foreground hover:text-foreground hover:bg-sidebar-accent/70 flex w-full items-center justify-center gap-2",
        "rounded-lg py-2 text-xs font-medium transition-colors outline-none focus-visible:ring-ring/50 focus-visible:ring-[3px]",
      )}
    >
      <span className="bg-primary/60 size-1 animate-pulse rounded-full" aria-hidden />
      Show older chats <span className="tabular-nums opacity-70">({remaining})</span>
    </button>
  );
}

const errorText = (err: unknown) => (err instanceof api.ApiError ? err.detail : "Something went wrong. Please try again.");
const ease = [0.22, 1, 0.36, 1] as const;

/** Re-render every minute so "5 min ago" stays true. */
function useNow(): Date {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => {
    const t = setInterval(() => setNow(new Date()), 60_000);
    return () => clearInterval(t);
  }, []);
  return now;
}

/**
 * `onNavigate` closes the drawer after a link is followed; `onClose` (drawer) shows an ✕ button;
 * `onCollapse` (desktop) shows a "hide sidebar" button.
 */
export function Sidebar({
  onNavigate,
  onClose,
  onCollapse,
}: {
  onNavigate?: () => void;
  onClose?: () => void;
  onCollapse?: () => void;
}) {
  const { email, logout } = useAuth();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const currentId = useMatch("/chat/:conversationId")?.params.conversationId;
  const onNewChat = !!useMatch("/chat");
  const now = useNow();
  const running = useRunningIds();
  const [toDelete, setToDelete] = useState<Conversation | null>(null);

  const chats = useQuery({ queryKey: ["conversations"], queryFn: api.listConversations });

  const remove = useMutation({
    mutationFn: (id: string) => api.deleteConversation(id),
    onSuccess: (_, id) => {
      queryClient.setQueryData<Conversation[]>(["conversations"], (list) => list?.filter((c) => c.id !== id));
      queryClient.removeQueries({ queryKey: ["conversation", id] });
      if (id === currentId) navigate("/chat", { replace: true });
      toast.success("Chat deleted");
    },
    onError: (err) => toast.error(errorText(err)),
    onSettled: () => setToDelete(null),
  });

  // Paging: the newest PAGE_SIZE chats first; scrolling to the end of the list reveals the next PAGE_SIZE.
  const all = chats.data ?? [];
  const [shown, setShown] = useState(PAGE_SIZE);
  const activeIndex = currentId ? all.findIndex((c) => c.id === currentId) : -1;
  // Never hide the chat that's open (e.g. reached by a link to an old chat).
  const limit = Math.max(shown, activeIndex >= 0 ? Math.ceil((activeIndex + 1) / PAGE_SIZE) * PAGE_SIZE : 0);
  const visible = all.slice(0, limit);
  const remaining = all.length - visible.length;

  const groups = CHAT_GROUPS.map((name) => ({
    name,
    items: visible.filter((c) => chatGroup(c.updated_at, now) === name),
  })).filter((g) => g.items.length > 0);

  return (
    <LayoutGroup id={onNavigate ? "sidebar-drawer" : "sidebar-aside"}>
    <div className="bg-sidebar text-sidebar-foreground flex h-full flex-col">
      <div className="space-y-3 p-3">
        <div className="flex items-center gap-2">
          <AppLogo withName className="min-w-0 flex-1 px-1.5 pt-1.5 pb-1" />
          {onClose && (
            <Button variant="ghost" size="icon" className="size-9 shrink-0" aria-label="Close the sidebar" onClick={onClose}>
              <X className="size-5" />
            </Button>
          )}
          {onCollapse && (
            <Tooltip>
              <TooltipTrigger asChild>
                <Button
                  variant="ghost"
                  size="icon"
                  className="text-muted-foreground hover:text-foreground size-8 shrink-0"
                  aria-label="Hide the sidebar"
                  onClick={onCollapse}
                >
                  <PanelLeftClose className="size-[1.15rem]" />
                </Button>
              </TooltipTrigger>
              <TooltipContent side="right">
                Hide sidebar <kbd className="ml-1 opacity-70">{SHORTCUT}</kbd>
              </TooltipContent>
            </Tooltip>
          )}
        </div>
        <Button
          className={cn(
            "h-10 w-full justify-start gap-2.5 rounded-xl font-semibold",
            "shadow-[inset_0_1px_0_rgb(255_255_255/0.22),0_6px_16px_-8px_var(--primary)] hover:brightness-[1.08]",
            onNewChat && "ring-primary/25 ring-offset-sidebar ring-2 ring-offset-2",
          )}
          onClick={() => {
            navigate("/chat");
            onNavigate?.();
          }}
        >
          <SquarePen /> New chat
        </Button>
      </div>
      <div aria-hidden className="via-sidebar-foreground/12 mx-3 h-px bg-gradient-to-r from-transparent to-transparent" />

      <ScrollArea className="min-h-0 flex-1">
        <nav aria-label="Chats" className="space-y-5 px-3 pt-3 pb-4">
          {chats.isPending && (
            <div className="space-y-1.5 pt-1" aria-label="Loading chats">
              {[0, 1, 2, 3, 4].map((i) => (
                <Skeleton key={i} className="h-12 w-full rounded-lg" style={{ opacity: 1 - i * 0.15 }} />
              ))}
            </div>
          )}

          {chats.isError && (
            <div className="text-muted-foreground space-y-2 px-2 pt-2 text-sm">
              <p>Couldn't load your chats.</p>
              <Button variant="outline" size="sm" onClick={() => chats.refetch()}>
                <RotateCw /> Try again
              </Button>
            </div>
          )}

          {chats.isSuccess && chats.data.length === 0 && (
            <p className="text-muted-foreground px-2 pt-2 text-sm leading-relaxed">
              No chats yet. Your questions will appear here.
            </p>
          )}

          {groups.map((g) => (
            <section key={g.name} aria-labelledby={`group-${g.name}`}>
              <h2
                id={`group-${g.name}`}
                className={cn(
                  "text-muted-foreground flex items-center gap-2 px-2.5 pb-1.5 text-[0.68rem] font-semibold tracking-[0.08em] uppercase",
                  "after:bg-sidebar-foreground/10 after:h-px after:flex-1",
                )}
              >
                {g.name}
              </h2>
              <ul className="space-y-0.5">
                <AnimatePresence initial={false}>
                  {g.items.map((c) => (
                    <ConversationItem
                      key={c.id}
                      conversation={c}
                      active={c.id === currentId}
                      working={running.split(",").includes(c.id)}
                      time={relativeTime(c.updated_at, now)}
                      onNavigate={onNavigate}
                      onDelete={() => setToDelete(c)}
                    />
                  ))}
                </AnimatePresence>
              </ul>
            </section>
          ))}

          {remaining > 0 && (
            <LoadMore remaining={remaining} onLoad={() => setShown(limit + PAGE_SIZE)} />
          )}
        </nav>
      </ScrollArea>

      <div className="p-2.5 pt-1">
        <div className="bg-background/70 flex items-center gap-1 rounded-xl border p-1.5 pl-2 shadow-xs">
        <span
          aria-hidden
          className="from-brand to-brand-bright grid size-8 shrink-0 place-items-center rounded-full bg-gradient-to-br text-xs font-semibold text-white uppercase shadow-sm ring-2 ring-white/60 dark:ring-white/10"
        >
          {email?.[0] ?? ""}
        </span>
        {email ? (
          <span className="min-w-0 flex-1 truncate px-1.5 text-sm" title={email}>
            {email}
          </span>
        ) : (
          <Skeleton className="mx-1.5 h-4 flex-1" />
        )}
        <ThemeMenu align="end" />
        <Tooltip>
          <TooltipTrigger asChild>
            <Button variant="ghost" size="icon" className="hover:text-destructive size-8" aria-label="Log out" onClick={logout}>
              <LogOut />
            </Button>
          </TooltipTrigger>
          <TooltipContent>Log out</TooltipContent>
        </Tooltip>
        </div>
      </div>

      <AlertDialog open={!!toDelete} onOpenChange={(open) => !open && !remove.isPending && setToDelete(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Delete this chat?</AlertDialogTitle>
            <AlertDialogDescription>
              “{toDelete?.title}” and all its messages will be deleted. This can't be undone.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={remove.isPending}>Cancel</AlertDialogCancel>
            <AlertDialogAction
              className="bg-destructive text-destructive-foreground hover:bg-destructive/90"
              disabled={remove.isPending}
              onClick={(e) => {
                e.preventDefault(); // keep the dialog open until the delete finishes
                if (toDelete) remove.mutate(toDelete.id);
              }}
            >
              {remove.isPending ? "Deleting…" : "Delete"}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
    </LayoutGroup>
  );
}

function ConversationItem({
  conversation,
  active,
  working,
  time,
  onNavigate,
  onDelete,
}: {
  conversation: Conversation;
  active: boolean;
  working: boolean;
  time: string;
  onNavigate?: () => void;
  onDelete: () => void;
}) {
  const queryClient = useQueryClient();
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(conversation.title);
  const inputRef = useRef<HTMLInputElement>(null);

  const rename = useMutation({
    mutationFn: (title: string) => api.renameConversation(conversation.id, title),
    onSuccess: (updated) => {
      queryClient.setQueryData<Conversation[]>(["conversations"], (list) =>
        list?.map((c) => (c.id === updated.id ? updated : c)),
      );
      queryClient.invalidateQueries({ queryKey: ["conversation", updated.id] });
    },
    onError: (err) => toast.error(errorText(err)),
  });

  useEffect(() => {
    if (editing) inputRef.current?.select();
  }, [editing]);

  function save() {
    const title = draft.split(/\s+/).filter(Boolean).join(" ");
    setEditing(false);
    if (title && title !== conversation.title) rename.mutate(title.slice(0, 200));
  }

  const shownTitle = rename.isPending ? rename.variables : conversation.title;

  return (
    <motion.li
      layout="position"
      initial={{ opacity: 0, height: 0 }}
      animate={{ opacity: 1, height: "auto" }}
      exit={{ opacity: 0, height: 0 }}
      transition={{ duration: 0.25, ease }}
      className="group relative"
    >
      {editing ? (
        <div className="flex items-center gap-1 py-0.5">
          <Input
            ref={inputRef}
            value={draft}
            maxLength={200}
            aria-label="Chat name"
            className="bg-background h-9"
            onChange={(e) => setDraft(e.target.value)}
            onBlur={save}
            onKeyDown={(e) => {
              if (e.key === "Enter") save();
              if (e.key === "Escape") setEditing(false);
            }}
          />
          <Button variant="ghost" size="icon" className="size-8" aria-label="Save name" onMouseDown={(e) => e.preventDefault()} onClick={save}>
            <Check />
          </Button>
          <Button
            variant="ghost"
            size="icon"
            className="size-8"
            aria-label="Cancel renaming"
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => setEditing(false)}
          >
            <X />
          </Button>
        </div>
      ) : (
        <>
          {active && (
            <motion.span
              layoutId="sidebar-active"
              transition={{ type: "spring", stiffness: 500, damping: 40 }}
              className="bg-background/90 dark:bg-sidebar-accent border-primary/15 absolute inset-0 rounded-lg border shadow-[0_1px_2px_rgb(0_0_0/0.05)]"
              aria-hidden
            >
              <span className="bg-primary absolute top-2.5 bottom-2.5 left-0 w-[3px] rounded-full" />
            </motion.span>
          )}
          <NavLink
            to={`/chat/${conversation.id}`}
            onClick={onNavigate}
            aria-current={active ? "page" : undefined}
            title={shownTitle}
            className={cn(
              // Full width: the title wraps at word boundaries (up to 2 lines) and ends at the sidebar edge.
              "relative block rounded-lg px-2.5 py-2 transition-colors duration-150 outline-none",
              "focus-visible:ring-ring/50 focus-visible:ring-[3px] pointer-coarse:pr-16",
              !active && "hover:bg-sidebar-accent",
            )}
          >
            <span className="flex items-start gap-2">
              <span
                className={cn(
                  "line-clamp-2 min-w-0 flex-1 text-sm leading-snug break-words",
                  active ? "font-medium" : "text-sidebar-foreground/90",
                )}
              >
                {shownTitle}
              </span>
              {working && (
                <span className="relative mt-1.5 flex size-2 shrink-0" aria-label="answering">
                  <span className="bg-primary absolute inline-flex size-full animate-ping rounded-full opacity-60" />
                  <span className="bg-primary relative inline-flex size-2 rounded-full" />
                </span>
              )}
            </span>
            <span className="text-muted-foreground mt-0.5 block text-xs">{time}</span>
          </NavLink>
          {/* Fades in over the end of the title on hover/focus, on a soft gradient so no text sits under the icons. */}
          <div
            className={cn(
              "pointer-events-none absolute top-1.5 right-1.5 flex gap-0.5 rounded-r-md opacity-0 transition-opacity duration-150",
              "bg-gradient-to-l to-transparent pl-6",
              active
                ? "from-background via-background dark:from-sidebar-accent dark:via-sidebar-accent"
                : "from-sidebar-accent via-sidebar-accent",
              "group-focus-within:pointer-events-auto group-focus-within:opacity-100 group-hover:pointer-events-auto group-hover:opacity-100",
              "pointer-coarse:pointer-events-auto pointer-coarse:bg-none pointer-coarse:opacity-100",
            )}
          >
            <Button
              variant="ghost"
              size="icon"
              className="hover:bg-background size-7"
              aria-label={`Rename “${conversation.title}”`}
              onClick={() => {
                setDraft(conversation.title);
                setEditing(true);
              }}
            >
              <Pencil className="size-3.5" />
            </Button>
            <Button
              variant="ghost"
              size="icon"
              className="hover:bg-background hover:text-destructive size-7"
              aria-label={`Delete “${conversation.title}”`}
              onClick={onDelete}
            >
              <Trash2 className="size-3.5" />
            </Button>
          </div>
        </>
      )}
    </motion.li>
  );
}
