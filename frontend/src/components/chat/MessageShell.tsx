// Layout + entrance animation shared by every message in the thread.
import type { ReactNode } from "react";
import { motion } from "motion/react";
import { BookOpenText } from "lucide-react";
import { cn } from "@/lib/utils";

const enter = { opacity: 0, y: 8 };
const shown = { opacity: 1, y: 0 };
const ease = [0.22, 1, 0.36, 1] as const;

/** Assistant side: the brand mark on the left, content on the right. */
export function AssistantShell({
  children,
  animate = true,
  className,
  label = "Assistant",
}: {
  children: ReactNode;
  animate?: boolean;
  className?: string;
  label?: string;
}) {
  return (
    <motion.article
      aria-label={label}
      initial={animate ? enter : false}
      animate={shown}
      exit={{ opacity: 0, y: -4, transition: { duration: 0.15 } }}
      transition={{ duration: 0.4, ease }}
      className={cn("flex gap-4", className)}
    >
      <span
        aria-hidden
        className="bg-primary/10 text-primary ring-primary/15 mt-0.5 hidden size-8 shrink-0 place-items-center rounded-lg ring-1 sm:grid"
      >
        <BookOpenText className="size-4" />
      </span>
      <div className="min-w-0 flex-1">{children}</div>
    </motion.article>
  );
}

/** User side: a soft bubble on the right. */
export function UserBubble({ text, animate = true }: { text: string; animate?: boolean }) {
  return (
    <motion.div
      initial={animate ? { opacity: 0, y: 8, scale: 0.98 } : false}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      exit={{ opacity: 0, transition: { duration: 0.15 } }}
      transition={{ duration: 0.35, ease }}
      className="flex justify-end"
    >
      <p
        aria-label="You"
        className="bg-secondary text-secondary-foreground text-answer max-w-[88%] rounded-2xl rounded-br-md px-4 py-2.5 whitespace-pre-wrap [overflow-wrap:anywhere] sm:max-w-[75%]"
      >
        {text}
      </p>
    </motion.div>
  );
}

/** The card most assistant messages sit in. */
export function TurnCard({ children, className }: { children: ReactNode; className?: string }) {
  // @container: what is inside (sources chips, clarify options) sizes itself by THIS card's width, so it
  // stays inside the card however wide the side panels make or leave the chat column.
  return <div className={cn("@container bg-card shadow-card min-w-0 rounded-xl border px-4 py-3.5 sm:px-5 sm:py-4", className)}>{children}</div>;
}
