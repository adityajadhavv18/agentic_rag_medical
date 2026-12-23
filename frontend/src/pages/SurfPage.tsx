// Full-screen surf game for study breaks. Loaded only when opened (three.js stays out of the chat bundle).
// Answers that are still streaming keep going in the background, because the run store lives outside this page.
//
// Loading: the "Paddling out…" screen shows first (it is also the route's download fallback, so the
// two steps look like one). The game is built only after that screen has painted, and the screen
// fades away once the game says its world has drawn.
import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { mountSurf } from "@/surf/game.js";
import { SurfLoader } from "@/components/SurfLoader";
import { Button } from "@/components/ui/button";

/** Never keep the loader up longer than this, even if the ready signal is missed. */
const MAX_WAIT_MS = 12_000;
/** Small pause after "ready" so the world's own fade-in has begun under the loader. */
const SETTLE_MS = 350;

type Phase = "loading" | "leaving" | "done" | "failed";

export default function SurfPage() {
  const host = useRef<HTMLDivElement>(null);
  const navigate = useNavigate();
  const [phase, setPhase] = useState<Phase>("loading");

  useEffect(() => {
    // Go back to the chat she came from; if the game was opened directly, go to a new chat.
    const exit = () => ((window.history.state?.idx ?? 0) > 0 ? navigate(-1) : navigate("/chat"));
    let game: ReturnType<typeof mountSurf> | undefined;
    let raf = 0;
    const timers: number[] = [];
    const reveal = () => {
      setPhase((p) => (p === "loading" ? "leaving" : p));
      timers.push(window.setTimeout(() => setPhase((p) => (p === "leaving" ? "done" : p)), 750));
    };

    // Two frames: the first schedules, the second runs after the loader is on screen.
    raf = requestAnimationFrame(() => {
      raf = requestAnimationFrame(() => {
        try {
          game = mountSurf(host.current!, { onExit: exit });
        } catch (e) {
          console.error(e);
          setPhase("failed");
          return;
        }
        const started = performance.now();
        const wait = () => {
          if (game!.isReady() || performance.now() - started > MAX_WAIT_MS) {
            timers.push(window.setTimeout(reveal, SETTLE_MS));
            return;
          }
          raf = requestAnimationFrame(wait);
        };
        raf = requestAnimationFrame(wait);
      });
    });

    return () => {
      cancelAnimationFrame(raf);
      timers.forEach(clearTimeout);
      game?.dispose();
    };
  }, [navigate]);

  return (
    <div ref={host} className="fixed inset-0 overflow-hidden bg-[#0a2a44] select-none" aria-label="Surf break">
      {(phase === "loading" || phase === "leaving") && <SurfLoader leaving={phase === "leaving"} />}
      {phase === "failed" && (
        <div className="grid h-full place-items-center p-8 text-white">
          <div className="max-w-[44ch] space-y-5">
            <p className="text-lg">
              This game needs WebGL 2 graphics, and this browser has it turned off. Turn on hardware acceleration in the
              browser settings, then reload.
            </p>
            <Button variant="secondary" onClick={() => navigate("/chat")}>
              Back to studying
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}
