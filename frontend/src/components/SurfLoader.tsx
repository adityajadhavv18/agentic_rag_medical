// Full-screen "paddling out" screen shown while the surf game downloads and builds its ocean.
// The ripples animate with transform/opacity only, so they keep moving even while the game
// briefly freezes the page to set up its graphics.
import { Waves } from "lucide-react";
import { cn } from "@/lib/utils";

export function SurfLoader({ leaving = false }: { leaving?: boolean }) {
  return (
    <div
      role="status"
      aria-live="polite"
      aria-busy={!leaving}
      className={cn(
        "fixed inset-0 z-10 grid place-items-center overflow-hidden text-white transition-opacity duration-700 ease-out",
        "bg-[radial-gradient(120%_90%_at_50%_100%,#11638a_0%,#0b3d5c_45%,#0a2a44_100%)]",
        leaving && "pointer-events-none opacity-0",
      )}
    >
      <div className="flex flex-col items-center gap-7 px-6 text-center">
        <div className="relative grid size-28 place-items-center">
          {[0, 1, 2].map((i) => (
            <span
              key={i}
              aria-hidden
              className="absolute inset-0 rounded-full border border-white/40 [animation:surf-ripple_2.4s_cubic-bezier(0.2,0.6,0.35,1)_infinite]"
              style={{ animationDelay: `${i * 0.8}s` }}
            />
          ))}
          <span className="grid size-16 place-items-center rounded-full bg-white/12 shadow-[0_0_40px_-6px_#5fd3ff] ring-1 ring-white/25 backdrop-blur-sm">
            <Waves className="size-7 [animation:surf-bob_2.4s_ease-in-out_infinite]" />
          </span>
        </div>
        <div className="space-y-1.5">
          <p className="font-display text-3xl tracking-tight">Paddling out…</p>
          <p className="text-sm text-white/70">Getting the ocean ready for your break</p>
        </div>
      </div>
    </div>
  );
}
