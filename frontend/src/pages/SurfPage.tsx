// Full-screen surf game for study breaks. Loaded only when opened (three.js stays out of the chat bundle).
// Answers that are still streaming keep going in the background, because the run store lives outside this page.
import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { mountSurf } from "@/surf/game.js";
import { Button } from "@/components/ui/button";

export default function SurfPage() {
  const host = useRef<HTMLDivElement>(null);
  const navigate = useNavigate();
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    // Go back to the chat she came from; if the game was opened directly, go to a new chat.
    const exit = () => ((window.history.state?.idx ?? 0) > 0 ? navigate(-1) : navigate("/chat"));
    let game: { dispose(): void } | undefined;
    try {
      game = mountSurf(host.current!, { onExit: exit });
    } catch (e) {
      console.error(e);
      setFailed(true);
    }
    return () => game?.dispose();
  }, [navigate]);

  return (
    <div ref={host} className="fixed inset-0 overflow-hidden bg-[#0a2a44] select-none" aria-label="Surf break">
      {failed && (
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
