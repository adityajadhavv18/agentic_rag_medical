// Settings: one gear button in the sidebar's account row. It opens a card with the surf break,
// the light/dark/system picker and log out, each with a one-line note on what it does.
import type { ReactNode } from "react";
import { useNavigate } from "react-router-dom";
import { LogOut, Monitor, Moon, Settings, Sun, Waves } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useAuth } from "@/lib/auth";
import { useTheme, type ThemeChoice } from "@/lib/theme";
import { loadSurfPage } from "@/lib/surf";
import { cn } from "@/lib/utils";

const THEMES: { value: ThemeChoice; label: string; icon: typeof Sun }[] = [
  { value: "light", label: "Light", icon: Sun },
  { value: "dark", label: "Dark", icon: Moon },
  { value: "system", label: "Auto", icon: Monitor },
];

/** Icon tile + title + one-line note, used by every row in the card. */
function Row({ icon, title, note, tone }: { icon: ReactNode; title: string; note: string; tone: string }) {
  return (
    <>
      <span
        className={cn(
          "grid size-9 shrink-0 place-items-center rounded-lg transition-transform duration-300 group-focus:scale-105",
          tone,
        )}
      >
        {icon}
      </span>
      <span className="min-w-0 flex-1">
        <span className="block text-sm leading-5 font-medium">{title}</span>
        <span className="text-muted-foreground block text-xs leading-4">{note}</span>
      </span>
    </>
  );
}

export function SettingsMenu({ onNavigate }: { onNavigate?: () => void }) {
  const navigate = useNavigate();
  const { logout } = useAuth();
  const { choice, setChoice } = useTheme();

  return (
    // Opening the menu starts downloading the game, so "Surf break" opens faster.
    <DropdownMenu onOpenChange={(open) => open && void loadSurfPage()}>
      <Tooltip>
        <TooltipTrigger asChild>
          <DropdownMenuTrigger asChild>
            <Button variant="ghost" size="icon" className="group size-8" aria-label="Settings">
              <Settings className="transition-transform duration-500 ease-out group-hover:rotate-45 group-data-[state=open]:rotate-90" />
            </Button>
          </DropdownMenuTrigger>
        </TooltipTrigger>
        <TooltipContent>Settings</TooltipContent>
      </Tooltip>

      <DropdownMenuContent
        side="top"
        align="end"
        sideOffset={10}
        collisionPadding={14}
        className="w-[min(18rem,calc(100vw-28px))] rounded-2xl p-1.5 shadow-[0_18px_48px_-16px_rgb(0_0_0/0.35)] duration-200"
      >
        <p className="text-muted-foreground px-2.5 pt-1.5 pb-1 text-[11px] font-semibold tracking-[0.12em] uppercase">
          Settings
        </p>

        {/* Surf break */}
        <DropdownMenuItem
          className="group gap-3 rounded-xl px-2 py-2"
          onSelect={() => {
            navigate("/surf");
            onNavigate?.();
          }}
        >
          <Row
            tone="bg-brand-bright/12 text-brand-bright"
            icon={<Waves className="text-brand-bright! size-[18px]" />}
            title="Surf break"
            note="A calm ocean game to unwind between chapters"
          />
        </DropdownMenuItem>

        {/* Appearance: three choices in one row; picking one keeps the card open. */}
        <div className="px-2 pt-2 pb-1.5">
          <div className="flex items-center gap-3 pb-2">
            <Row
              tone="bg-amber-500/12 text-amber-600 dark:text-amber-300"
              icon={<Sun className="size-[18px]" />}
              title="Appearance"
              note="Light, dark, or follow your device"
            />
          </div>
          <div className="bg-muted/70 grid grid-cols-3 gap-1 rounded-xl p-1" role="group" aria-label="Theme">
            {THEMES.map(({ value, label, icon: Icon }) => (
              <DropdownMenuItem
                key={value}
                aria-pressed={choice === value}
                onSelect={(e) => {
                  e.preventDefault();
                  setChoice(value);
                }}
                className={cn(
                  "justify-center gap-1.5 rounded-lg px-1 py-1.5 text-xs font-medium transition-all duration-200",
                  choice === value
                    ? "bg-background text-foreground focus:bg-background shadow-sm ring-1 ring-black/5 dark:ring-white/10 [&_svg]:text-primary!"
                    : "text-muted-foreground",
                )}
              >
                <Icon className="size-3.5" /> {label}
              </DropdownMenuItem>
            ))}
          </div>
        </div>

        <DropdownMenuSeparator className="mx-2 my-1.5" />

        {/* Log out */}
        <DropdownMenuItem variant="destructive" className="group gap-3 rounded-xl px-2 py-2" onSelect={logout}>
          <Row
            tone="bg-destructive/10"
            icon={<LogOut className="size-[18px]" />}
            title="Log out"
            note="Sign out of Andromeda on this device"
          />
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
