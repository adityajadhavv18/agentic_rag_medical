/** Times shown in the sidebar: "just now", "5 min ago", "3 h ago", "Yesterday", "4 days ago", "12 Nov". */

const MINUTE = 60_000;
const HOUR = 60 * MINUTE;
const DAY = 24 * HOUR;

function startOfDay(d: Date): number {
  return new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
}

export function relativeTime(iso: string, now = new Date()): string {
  const t = new Date(iso);
  const diff = now.getTime() - t.getTime();
  if (diff < MINUTE) return "just now";
  if (diff < HOUR) return `${Math.floor(diff / MINUTE)} min ago`;
  const days = Math.round((startOfDay(now) - startOfDay(t)) / DAY);
  if (days <= 0) return `${Math.floor(diff / HOUR)} h ago`;
  if (days === 1) return "Yesterday";
  if (days < 7) return `${days} days ago`;
  return t.toLocaleDateString(undefined, {
    day: "numeric",
    month: "short",
    ...(t.getFullYear() !== now.getFullYear() ? { year: "numeric" } : {}),
  });
}

export type ChatGroup = "Today" | "Previous 7 days" | "Older";
export const CHAT_GROUPS: ChatGroup[] = ["Today", "Previous 7 days", "Older"];

export function chatGroup(iso: string, now = new Date()): ChatGroup {
  const days = Math.round((startOfDay(now) - startOfDay(new Date(iso))) / DAY);
  if (days <= 0) return "Today";
  if (days <= 7) return "Previous 7 days";
  return "Older";
}
