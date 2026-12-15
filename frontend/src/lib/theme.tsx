/**
 * Light / dark mode. "system" follows the OS setting (and changes live with it); the toggle picks
 * light or dark explicitly. The choice is saved in localStorage; index.html applies it before React
 * loads so the page never flashes the wrong colours.
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";

export type ThemeChoice = "light" | "dark" | "system";
type Resolved = "light" | "dark";

const KEY = "mbbs.theme";
const media = () => window.matchMedia("(prefers-color-scheme: dark)");

function readChoice(): ThemeChoice {
  const v = localStorage.getItem(KEY);
  return v === "light" || v === "dark" ? v : "system";
}

function resolve(choice: ThemeChoice): Resolved {
  if (choice !== "system") return choice;
  return media().matches ? "dark" : "light";
}

interface ThemeState {
  choice: ThemeChoice;
  resolved: Resolved;
  setChoice: (c: ThemeChoice) => void;
  /** Flip between light and dark (leaves "system"). */
  toggle: () => void;
}

const ThemeContext = createContext<ThemeState | null>(null);

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [choice, setChoiceState] = useState<ThemeChoice>(readChoice);
  const [resolved, setResolved] = useState<Resolved>(() => resolve(readChoice()));

  useEffect(() => {
    const apply = () => {
      const r = resolve(choice);
      setResolved(r);
      document.documentElement.classList.toggle("dark", r === "dark");
    };
    apply();
    if (choice !== "system") return;
    const m = media();
    m.addEventListener("change", apply);
    return () => m.removeEventListener("change", apply);
  }, [choice]);

  const setChoice = useCallback((c: ThemeChoice) => {
    if (c === "system") localStorage.removeItem(KEY);
    else localStorage.setItem(KEY, c);
    // Apply right away (not after React re-renders) so the toggle's transition captures the new colours.
    document.documentElement.classList.toggle("dark", resolve(c) === "dark");
    setChoiceState(c);
  }, []);

  const toggle = useCallback(() => setChoice(resolve(readChoice()) === "dark" ? "light" : "dark"), [setChoice]);

  const value = useMemo(() => ({ choice, resolved, setChoice, toggle }), [choice, resolved, setChoice, toggle]);
  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>;
}

export function useTheme(): ThemeState {
  const ctx = useContext(ThemeContext);
  if (!ctx) throw new Error("useTheme must be used inside <ThemeProvider>");
  return ctx;
}
