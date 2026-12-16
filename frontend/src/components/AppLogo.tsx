// The Andromeda mark (+ optional wordmark). Size the mark with `markClassName` (default size-8).
import { AndromedaMark } from "@/components/AndromedaMark";
import { cn } from "@/lib/utils";

export const APP_NAME = "Andromeda";
// A personal dedication (shown under the name on the login page and the welcome screen).
export const TAGLINE = "Made with love for my favourite future doctor";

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
