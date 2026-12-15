/**
 * One-click light/dark switch (top right). The new colours spread out from the button as a circle
 * (View Transitions; instant where unsupported or when the system asks for reduced motion).
 * Until it's used, the app follows the system setting and changes with it automatically.
 */
import type { MouseEvent } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Moon, Sun } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useTheme } from "@/lib/theme";
import { cn } from "@/lib/utils";

/** How long the colour wave takes to cross the screen. */
const WAVE_MS = 1200;

type ViewTransitionDoc = Document & {
  startViewTransition?: (update: () => void) => { ready: Promise<void> };
};

export function ThemeToggle({ className }: { className?: string }) {
  const { resolved, choice, setChoice } = useTheme();
  const next = resolved === "dark" ? "light" : "dark";

  function onClick(e: MouseEvent<HTMLButtonElement>) {
    const doc = document as ViewTransitionDoc;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!doc.startViewTransition || reduce) {
      setChoice(next);
      return;
    }
    const rect = e.currentTarget.getBoundingClientRect();
    const x = rect.left + rect.width / 2;
    const y = rect.top + rect.height / 2;
    const radius = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
    const transition = doc.startViewTransition(() => setChoice(next));
    transition.ready
      .then(() => {
        document.documentElement.animate(
          { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${radius}px at ${x}px ${y}px)`] },
          // Slow, even glide: eases in and out so it reads as a wave across the screen, not a flash.
          { duration: WAVE_MS, easing: "cubic-bezier(0.65, 0, 0.35, 1)", pseudoElement: "::view-transition-new(root)" },
        );
      })
      .catch(() => {});
  }

  const label = `Switch to ${next} mode`;
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button
          variant="ghost"
          size="icon"
          aria-label={label}
          onClick={onClick}
          className={cn("text-muted-foreground hover:text-foreground relative size-9 overflow-hidden", className)}
        >
          <AnimatePresence mode="wait" initial={false}>
            <motion.span
              key={resolved}
              initial={{ rotate: -90, scale: 0.5, opacity: 0 }}
              animate={{ rotate: 0, scale: 1, opacity: 1 }}
              exit={{ rotate: 90, scale: 0.5, opacity: 0 }}
              transition={{ duration: 0.25, ease: [0.22, 1, 0.36, 1] }}
              className="grid place-items-center"
            >
              {resolved === "dark" ? <Moon className="size-[1.1rem]" /> : <Sun className="size-[1.1rem]" />}
            </motion.span>
          </AnimatePresence>
        </Button>
      </TooltipTrigger>
      <TooltipContent side="bottom">
        {label}
        {choice === "system" && <span className="block opacity-70">Now following your system</span>}
      </TooltipContent>
    </Tooltip>
  );
}
