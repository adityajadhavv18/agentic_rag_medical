// /login and /register: a centred card with email + password (min 8 characters).
import { useState, type FormEvent } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { motion } from "motion/react";
import { Loader2 } from "lucide-react";
import { ApiError, MOCK } from "@/api";
import { AndromedaMark } from "@/components/AndromedaMark";
import { APP_NAME, TAGLINE } from "@/components/AppLogo";
import { ThemeToggle } from "@/components/ThemeToggle";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { useAuth } from "@/lib/auth";

const MIN_PASSWORD = 8;

export default function AuthPage({ mode }: { mode: "login" | "register" }) {
  const isLogin = mode === "login";
  const { login, register } = useAuth();
  const navigate = useNavigate();
  const from = (useLocation().state as { from?: string } | null)?.from;

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState(false);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    if (password.length < MIN_PASSWORD) {
      setError(`Password must be at least ${MIN_PASSWORD} characters.`);
      return;
    }
    setPending(true);
    try {
      await (isLogin ? login : register)(email.trim(), password);
      navigate(from?.startsWith("/chat") ? from : "/chat", { replace: true });
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Something went wrong. Please try again.");
      setPending(false);
    }
  }

  return (
    <main className="bg-background relative grid min-h-dvh place-items-center overflow-hidden px-4 py-10">
      {/* Soft brand glow + faint dot grid: depth without a heavy gradient. */}
      <div aria-hidden className="pointer-events-none absolute inset-0">
        <div className="bg-brand-bright/15 dark:bg-brand-bright/10 absolute -top-40 left-1/2 h-[28rem] w-[44rem] -translate-x-1/2 rounded-full blur-3xl" />
        <div className="absolute inset-0 [mask-image:radial-gradient(ellipse_at_top,black_20%,transparent_70%)] bg-[radial-gradient(var(--border)_1px,transparent_1px)] [background-size:22px_22px]" />
      </div>

      <div className="absolute top-[max(1rem,env(safe-area-inset-top))] right-4">
        <ThemeToggle />
      </div>

      <motion.div
        initial={{ opacity: 0, y: 14 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.6, ease: [0.22, 1, 0.36, 1] }}
        className="relative w-full max-w-sm space-y-6"
      >
        <div className="flex flex-col items-center gap-3 text-center">
          <AndromedaMark animated className="size-20 drop-shadow-[0_3px_8px_rgb(0_154_218/0.22)]" />
          <div>
            <h1 className="font-display text-[2rem] leading-tight font-semibold">{APP_NAME}</h1>
            <p className="text-muted-foreground mt-1 text-sm">{TAGLINE}</p>
          </div>
        </div>

        <Card className="bg-card/90 shadow-[0_10px_40px_-12px_rgb(0_0_0/0.15)] backdrop-blur-sm">
          <CardHeader>
            <CardTitle className="font-display text-xl font-semibold">{isLogin ? "Log in" : "Create your account"}</CardTitle>
            <CardDescription>
              {isLogin ? "Welcome back. Pick up where you left off." : "Free for your own study. Takes a few seconds."}
            </CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={onSubmit} className="space-y-4" noValidate>
              <div className="space-y-2">
                <Label htmlFor="email">Email</Label>
                <Input
                  id="email"
                  type="email"
                  autoComplete="email"
                  required
                  autoFocus
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  aria-invalid={!!error || undefined}
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="password">Password</Label>
                <Input
                  id="password"
                  type="password"
                  autoComplete={isLogin ? "current-password" : "new-password"}
                  required
                  minLength={MIN_PASSWORD}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  aria-invalid={!!error || undefined}
                  aria-describedby={isLogin ? undefined : "password-hint"}
                />
                {!isLogin && (
                  <p id="password-hint" className="text-muted-foreground text-xs">
                    At least {MIN_PASSWORD} characters.
                  </p>
                )}
              </div>

              {error && (
                <motion.p
                  key={error}
                  role="alert"
                  initial={{ opacity: 0, x: -4 }}
                  animate={{ opacity: 1, x: [0, -4, 4, -2, 0] }}
                  transition={{ duration: 0.35 }}
                  className="text-destructive bg-destructive/[0.06] rounded-md px-3 py-2 text-sm"
                >
                  {error}
                </motion.p>
              )}

              <Button type="submit" size="lg" className="w-full" disabled={pending || !email.trim() || !password}>
                {pending && <Loader2 className="animate-spin" />}
                {isLogin ? "Log in" : "Create account"}
              </Button>
            </form>
          </CardContent>
        </Card>

        <p className="text-muted-foreground text-center text-sm">
          {isLogin ? "No account yet? " : "Already have an account? "}
          <Link
            to={isLogin ? "/register" : "/login"}
            state={from ? { from } : undefined}
            className="text-primary font-medium underline-offset-4 hover:underline focus-visible:underline"
          >
            {isLogin ? "Create one" : "Log in"}
          </Link>
        </p>

        {MOCK && (
          <p className="text-muted-foreground text-center text-xs">
            Mock mode · demo account: demo@example.com / demo12345
          </p>
        )}
      </motion.div>
    </main>
  );
}
