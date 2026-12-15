// Placeholder mark until the real logo is designed: an open book in the brand blue.
import { BookOpenText } from "lucide-react";
import { cn } from "@/lib/utils";

export function AppLogo({ className, withName = false }: { className?: string; withName?: boolean }) {
  return (
    <span className={cn("inline-flex items-center gap-2.5", className)}>
      <span className="bg-primary text-primary-foreground grid size-8 shrink-0 place-items-center rounded-lg" aria-hidden>
        <BookOpenText className="size-4.5" />
      </span>
      {withName && <span className="font-display truncate text-[1.08rem] font-semibold">MBBS Study Assistant</span>}
    </span>
  );
}

export const APP_NAME = "MBBS Study Assistant";
export const TAGLINE = "Answers from your four MBBS textbooks, with page citations";
