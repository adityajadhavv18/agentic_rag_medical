import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import { MotionConfig } from "motion/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Toaster } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import { AuthProvider } from "@/lib/auth";
import { ThemeProvider } from "@/lib/theme";
import App from "./App";
import "./index.css";

// Mock mode: open /?resetmock to wipe the fake data (chats, accounts) and log out.
if (import.meta.env.VITE_MOCK === "1" && new URLSearchParams(location.search).has("resetmock")) {
  localStorage.removeItem("mbbs.mock.db.v1");
  localStorage.removeItem("mbbs.token");
  history.replaceState(null, "", "/login");
}

const queryClient = new QueryClient({
  defaultOptions: {
    queries: { retry: false, refetchOnWindowFocus: false, staleTime: 30_000 },
  },
});

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <MotionConfig reducedMotion="user">
    <ThemeProvider>
      <QueryClientProvider client={queryClient}>
        <BrowserRouter>
          <AuthProvider>
            <TooltipProvider delayDuration={300}>
              <App />
              {/* Bottom-centre, lifted above the composer so a toast never covers what you're typing. */}
              <Toaster position="bottom-center" offset={{ bottom: 112 }} mobileOffset={{ bottom: 112 }} />
            </TooltipProvider>
          </AuthProvider>
        </BrowserRouter>
      </QueryClientProvider>
    </ThemeProvider>
    </MotionConfig>
  </StrictMode>,
);
