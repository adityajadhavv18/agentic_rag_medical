// The Andromeda mark (+ optional wordmark). Size the mark with `markClassName` (default size-8).
import { AndromedaMark } from "@/components/AndromedaMark";
import { cn } from "@/lib/utils";

export const APP_NAME = "Andromeda";
export const TAGLINE = "Answers from your four MBBS textbooks, with page citations";

export function AppLogo({
  className,
  markClassName,
  withName = false,
}: {
  className?: string;
  markClassName?: string;
  withName?: boolean;
}) {
  return (
    <span className={cn("inline-flex items-center gap-2.5", className)}>
      <AndromedaMark className={cn("size-9 shrink-0", markClassName)} />
      {withName && <span className="font-display truncate text-[1.12rem] font-semibold tracking-tight">{APP_NAME}</span>}
    </span>
  );
}
