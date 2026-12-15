/**
 * Who is logged in. The token lives in localStorage (api.ts); this keeps a React copy so pages re-render
 * when it changes. Any 401 from the API clears it and sends the user to /login.
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { Navigate, Outlet, useLocation, useNavigate } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import * as api from "@/api";
import { resetStartup } from "@/lib/startup";

interface AuthState {
  token: string | null;
  /** From GET /auth/me; null while loading. */
  email: string | null;
  login: (email: string, password: string) => Promise<void>;
  register: (email: string, password: string) => Promise<void>;
  logout: () => void;
}

const AuthContext = createContext<AuthState | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [token, setToken] = useState<string | null>(api.getToken);
  const queryClient = useQueryClient();
  const navigate = useNavigate();

  const logout = useCallback(() => {
    api.logout();
    queryClient.clear(); // forget the previous user's chats
    resetStartup();
    setToken(null);
    navigate("/login", { replace: true });
  }, [queryClient, navigate]);

  // A 401 anywhere (expired or forged token): api.ts already cleared the token.
  useEffect(() => {
    api.setUnauthorizedHandler(logout);
    return () => api.setUnauthorizedHandler(() => {});
  }, [logout]);

  const me = useQuery({ queryKey: ["me"], queryFn: api.getMe, enabled: !!token, staleTime: Infinity });

  const login = useCallback(
    async (email: string, password: string) => {
      await api.login(email, password);
      queryClient.clear();
      resetStartup();
      setToken(api.getToken());
    },
    [queryClient],
  );

  const register = useCallback(
    async (email: string, password: string) => {
      await api.register(email, password);
      queryClient.clear();
      resetStartup();
      setToken(api.getToken());
    },
    [queryClient],
  );

  const value = useMemo(
    () => ({ token, email: me.data?.email ?? null, login, register, logout }),
    [token, me.data, login, register, logout],
  );
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthState {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside <AuthProvider>");
  return ctx;
}

/** Route guard: no token -> /login (remembering where the user was going). */
export function RequireAuth() {
  const { token } = useAuth();
  const location = useLocation();
  if (!token) return <Navigate to="/login" replace state={{ from: location.pathname }} />;
  return <Outlet />;
}

/** /login and /register: already logged in -> straight to the chat. */
export function RedirectIfAuthed() {
  const { token } = useAuth();
  if (token) return <Navigate to="/chat" replace />;
  return <Outlet />;
}
