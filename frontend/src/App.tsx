import { lazy, Suspense } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import { RedirectIfAuthed, RequireAuth } from "@/lib/auth";

// Each area loads only when first visited (the login page doesn't download the chat, markdown or PDF code).
const AuthPage = lazy(() => import("@/pages/AuthPage"));
const ChatLayout = lazy(() => import("@/components/layout/ChatLayout"));
const ChatPage = lazy(() => import("@/pages/ChatPage"));

function PageFallback() {
  return (
    <div className="grid h-dvh place-items-center" aria-busy="true" aria-label="Loading">
      <span className="border-primary/25 border-t-primary size-6 animate-spin rounded-full border-2" />
    </div>
  );
}

export default function App() {
  return (
    <Suspense fallback={<PageFallback />}>
      <Routes>
        <Route element={<RedirectIfAuthed />}>
          <Route path="/login" element={<AuthPage mode="login" />} />
          {/* Sign-up is closed: /register just goes to login. */}
          <Route path="/register" element={<Navigate to="/login" replace />} />
        </Route>
        <Route element={<RequireAuth />}>
          <Route element={<ChatLayout />}>
            <Route path="/chat" element={<ChatPage />} />
            <Route path="/chat/:conversationId" element={<ChatPage />} />
          </Route>
        </Route>
        <Route path="*" element={<Navigate to="/chat" replace />} />
      </Routes>
    </Suspense>
  );
}
