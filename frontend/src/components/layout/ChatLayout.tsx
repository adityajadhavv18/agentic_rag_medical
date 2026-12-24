/**
 * The logged-in frame, three columns:
 *   left   sidebar: on desktop it can be hidden/shown (button or ⌘B / Ctrl+B, remembered);
 *          below 768 px it's a slide-in drawer opened from the top bar
 *   centre the chat (+ the thought-of-the-day card on top)
 *   right  the textbook PDF panel, closed until a citation is clicked (a sheet on narrower screens)
 * Also fires the once-per-load warmup + quote calls.
 */
import { lazy, Suspense, useCallback, useEffect, useState } from "react";
import { Outlet, useLocation, useMatch, useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { AnimatePresence, motion } from "motion/react";
import { Menu, PanelLeftOpen, SquarePen } from "lucide-react";
import { listConversations } from "@/api";
import { APP_NAME } from "@/components/AppLogo";
import { QuoteButton, QuoteCard } from "@/components/chat/QuoteCard";
import { SHORTCUT, Sidebar } from "@/components/layout/Sidebar";
import { ThemeToggle } from "@/components/ThemeToggle";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetDescription, SheetTitle } from "@/components/ui/sheet";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useAuth } from "@/lib/auth";
import { PdfPanelFallback } from "@/components/pdf/PdfLoader";
import { PdfPanelProvider, usePdfPanel } from "@/lib/pdf-panel";
import { useStartup } from "@/lib/startup";
import { useMediaQuery } from "@/lib/use-media-query";

const loadPdfPanel = () => import("@/components/pdf/PdfPanel");
const PdfPanel = lazy(loadPdfPanel);

const SIDEBAR_KEY = "mbbs.sidebar";
const SIDEBAR_WIDTH = 280; // 8 px gap + the floating panel
const ease = [0.22, 1, 0.36, 1] as const;

export default function ChatLayout() {
  return (
    <PdfPanelProvider>
      <Frame />
    </PdfPanelProvider>
  );
}

function Frame() {
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem(SIDEBAR_KEY) === "hidden");
  const isDesktop = useMediaQuery("(min-width: 768px)");
  const navigate = useNavigate();
  const { token } = useAuth();
  const pdf = usePdfPanel();
  const currentId = useMatch("/chat/:conversationId")?.params.conversationId;
  const chats = useQuery({ queryKey: ["conversations"], queryFn: listConversations });
  const title = currentId ? (chats.data?.find((c) => c.id === currentId)?.title ?? "") : APP_NAME;

  useStartup(!!token);

  // Fetch the PDF viewer's code quietly once the chat has settled, so the first citation click doesn't wait for it.
  useEffect(() => {
    const t = setTimeout(() => void loadPdfPanel().catch(() => {}), 3000);
    return () => clearTimeout(t);
  }, []);

  // The PDF belongs to the chat it was opened from: switching chats (or starting a new one) closes it.
  // Books already opened stay loaded in the background, so reopening is instant.
  const { pathname } = useLocation();
  const { close } = pdf;
  useEffect(() => close(), [pathname, close]);

  const setSidebarHidden = useCallback((hidden: boolean) => {
    setCollapsed(hidden);
    if (hidden) localStorage.setItem(SIDEBAR_KEY, "hidden");
    else localStorage.removeItem(SIDEBAR_KEY);
  }, []);

  // ⌘B / Ctrl+B: hide or show the sidebar (the drawer on small screens).
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if ((e.metaKey || e.ctrlKey) && !e.shiftKey && !e.altKey && e.key.toLowerCase() === "b") {
        e.preventDefault();
        if (isDesktop) setSidebarHidden(!collapsed);
        else setDrawerOpen((o) => !o);
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [isDesktop, collapsed, setSidebarHidden]);

  return (
    <div className="bg-background flex h-dvh overflow-hidden">
      <motion.aside
        initial={false}
        animate={{ width: collapsed ? 0 : SIDEBAR_WIDTH }}
        transition={{ duration: 0.35, ease }}
        className="hidden shrink-0 overflow-hidden md:block"
        inert={collapsed}
        aria-hidden={collapsed}
      >
        {/* Fixed inner width: the panel slides out instead of squashing. Floats with a small gap around it. */}
        <div className="h-full py-2 pl-2" style={{ width: SIDEBAR_WIDTH }}>
          <div className="panel-surface h-full overflow-hidden">
            <Sidebar onCollapse={() => setSidebarHidden(true)} />
          </div>
        </div>
      </motion.aside>

      <Sheet open={drawerOpen} onOpenChange={setDrawerOpen}>
        <SheetContent
          side="left"
          className="w-sidebar bg-sidebar gap-0 border-r-0 p-0 pt-[env(safe-area-inset-top)] pb-[env(safe-area-inset-bottom)] max-w-[86vw] sm:max-w-none [&>button]:hidden"
        >
          <SheetTitle className="sr-only">Chats</SheetTitle>
          <SheetDescription className="sr-only">Your conversations, new chat, theme and logout</SheetDescription>
          <Sidebar onNavigate={() => setDrawerOpen(false)} onClose={() => setDrawerOpen(false)} />
        </SheetContent>
      </Sheet>

      <div className="relative flex min-w-0 flex-1 flex-col">
        {/* Top bar. Left: menu (phones) or "show sidebar" (desktop, when hidden). Centre: chat title.
            Right: new chat (phones) + the light/dark toggle. Borderless on desktop so it stays quiet. */}
        <header className="bg-background/85 flex h-14 shrink-0 items-center gap-1 border-b px-2 pt-[env(safe-area-inset-top)] backdrop-blur [box-sizing:content-box] md:h-13 md:border-b-0 md:px-3">
          {/* Both sides share the spare width equally, so the title stays truly centred. */}
          <div className="flex min-w-0 flex-1 basis-0 items-center">
            <Button variant="ghost" size="icon" className="md:hidden" aria-label="Open chats" onClick={() => setDrawerOpen(true)}>
              <Menu />
            </Button>
            <AnimatePresence>
              {collapsed && (
                <motion.div
                  initial={{ opacity: 0, x: -8 }}
                  animate={{ opacity: 1, x: 0 }}
                  exit={{ opacity: 0, x: -8 }}
                  transition={{ duration: 0.25, delay: 0.1, ease }}
                  className="hidden items-center gap-0.5 md:flex"
                >
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    variant="ghost"
                    size="icon"
                    className="size-8"
                    aria-label="Show the sidebar"
                    onClick={() => setSidebarHidden(false)}
                  >
                    <PanelLeftOpen className="size-[1.15rem]" />
                  </Button>
                </TooltipTrigger>
                <TooltipContent side="right">
                  Show sidebar <kbd className="ml-1 opacity-70">{SHORTCUT}</kbd>
                </TooltipContent>
              </Tooltip>
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button variant="ghost" size="icon" className="size-8" aria-label="New chat" onClick={() => navigate("/chat")}>
                    <SquarePen className="size-4" />
                  </Button>
                </TooltipTrigger>
                <TooltipContent side="right">New chat</TooltipContent>
              </Tooltip>
                </motion.div>
              )}
            </AnimatePresence>
          </div>

          <span className="text-foreground/80 max-w-[60%] min-w-0 shrink truncate text-center text-sm font-medium">
            {currentId ? title : <span className="md:hidden">{title}</span>}
          </span>

          <div className="flex min-w-0 flex-1 basis-0 items-center justify-end">
            <Button variant="ghost" size="icon" className="md:hidden" aria-label="New chat" onClick={() => navigate("/chat")}>
              <SquarePen />
            </Button>
            <QuoteButton />
            <ThemeToggle />
          </div>
        </header>

        <QuoteCard />
        <main className="min-h-0 flex-1">
          <Outlet />
        </main>
      </div>

      {pdf.books.length > 0 && (
        <Suspense fallback={<PdfPanelFallback />}>
          <PdfPanel />
        </Suspense>
      )}
    </div>
  );
}
