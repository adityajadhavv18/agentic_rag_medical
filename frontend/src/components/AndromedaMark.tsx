/**
 * The Andromeda mark: a spiral galaxy seen at a tilt (like the real Andromeda): two tapering arms around a
 * bright core, with a scatter of stars and sparkles. Transparent: it sits directly on the page, and its colours
 * come from theme tokens (--logo-*, in index.css), so it glows on dark and stays crisp blue on light.
 *
 * `animated` (hero use: welcome screen, login): the arms turn slowly inside the tilted disc and the stars
 * twinkle. Both stop when the system asks for reduced motion.
 *
 * Arms are logarithmic spirals that taper from core to tip (generated once, stored as paths).
 */
import { useId, type CSSProperties } from "react";
import { cn } from "@/lib/utils";

const ARM_A = "M42.80 32.00 L42.89 33.13 L42.86 34.29 L42.72 35.45 L42.46 36.61 L42.09 37.75 L41.59 38.88 L40.98 39.97 L40.25 41.01 L39.40 41.99 L38.44 42.90 L37.38 43.73 L36.22 44.46 L34.97 45.09 L33.63 45.60 L32.22 45.98 L30.75 46.23 L29.22 46.33 L27.66 46.28 L26.07 46.07 L24.47 45.70 L22.88 45.15 L21.32 44.43 L19.79 43.54 L18.33 42.47 L16.94 41.23 L15.66 39.82 L14.49 38.24 L13.45 36.51 L12.58 34.64 L11.87 32.63 L11.36 30.51 L11.05 28.28 L10.97 25.96 L11.13 23.58 L11.53 21.16 L12.20 18.73 L13.14 16.30 L14.36 13.91 L15.85 11.58 L17.63 9.35 L17.89 9.77 L16.25 12.09 L14.92 14.48 L13.88 16.91 L13.14 19.35 L12.67 21.77 L12.48 24.13 L12.53 26.41 L12.82 28.59 L13.31 30.65 L14.00 32.57 L14.86 34.33 L15.86 35.93 L16.98 37.35 L18.21 38.60 L19.50 39.66 L20.85 40.54 L22.23 41.23 L23.61 41.76 L24.99 42.11 L26.34 42.29 L27.64 42.33 L28.89 42.23 L30.06 42.00 L31.15 41.65 L32.14 41.21 L33.04 40.68 L33.83 40.08 L34.52 39.43 L35.09 38.73 L35.56 38.01 L35.91 37.28 L36.17 36.55 L36.33 35.84 L36.39 35.15 L36.37 34.49 L36.27 33.88 L36.11 33.32 L35.88 32.82 L35.61 32.38 L35.30 32.00Z";
const ARM_B = "M21.20 32.00 L21.11 30.87 L21.14 29.71 L21.28 28.55 L21.54 27.39 L21.91 26.25 L22.41 25.12 L23.02 24.03 L23.75 22.99 L24.60 22.01 L25.56 21.10 L26.62 20.27 L27.78 19.54 L29.03 18.91 L30.37 18.40 L31.78 18.02 L33.25 17.77 L34.78 17.67 L36.34 17.72 L37.93 17.93 L39.53 18.30 L41.12 18.85 L42.68 19.57 L44.21 20.46 L45.67 21.53 L47.06 22.77 L48.34 24.18 L49.51 25.76 L50.55 27.49 L51.42 29.36 L52.13 31.37 L52.64 33.49 L52.95 35.72 L53.03 38.04 L52.87 40.42 L52.47 42.84 L51.80 45.27 L50.86 47.70 L49.64 50.09 L48.15 52.42 L46.37 54.65 L46.11 54.23 L47.75 51.91 L49.08 49.52 L50.12 47.09 L50.86 44.65 L51.33 42.23 L51.52 39.87 L51.47 37.59 L51.18 35.41 L50.69 33.35 L50.00 31.43 L49.14 29.67 L48.14 28.07 L47.02 26.65 L45.79 25.40 L44.50 24.34 L43.15 23.46 L41.77 22.77 L40.39 22.24 L39.01 21.89 L37.66 21.71 L36.36 21.67 L35.11 21.77 L33.94 22.00 L32.85 22.35 L31.86 22.79 L30.96 23.32 L30.17 23.92 L29.48 24.57 L28.91 25.27 L28.44 25.99 L28.09 26.72 L27.83 27.45 L27.67 28.16 L27.61 28.85 L27.63 29.51 L27.73 30.12 L27.89 30.68 L28.12 31.18 L28.39 31.62 L28.70 32.00Z";
const TILT = "translate(32 32) rotate(-32) scale(1 .66) translate(-32 -32)";

const twinkleStyle = (i: number): CSSProperties => ({
  animation: `logo-twinkle ${2.6 + (i % 4) * 0.7}s ease-in-out ${(i * 0.45) % 3}s infinite`,
});

export function AndromedaMark({ animated = false, className }: { animated?: boolean; className?: string }) {
  const id = useId().replace(/:/g, "");
  const twinkle = animated;
  return (
    <svg viewBox="0 0 64 64" className={cn("block overflow-visible", className)} aria-hidden focusable="false">
      <defs>
        <linearGradient id={`${id}-arm`} x1="0" y1="1" x2="1" y2="0">
          <stop offset="0" style={{ stopColor: "var(--logo-arm-a)" }} />
          <stop offset="1" style={{ stopColor: "var(--logo-arm-b)" }} />
        </linearGradient>
        <radialGradient id={`${id}-glow`} cx=".5" cy=".5" r=".5">
          <stop offset="0" style={{ stopColor: "var(--logo-glow)", stopOpacity: 0.5 }} />
          <stop offset="1" style={{ stopColor: "var(--logo-glow)", stopOpacity: 0 }} />
        </radialGradient>
        <radialGradient id={`${id}-core`} cx=".5" cy=".5" r=".5">
          <stop offset="0" stopColor="#fff" />
          <stop offset=".55" style={{ stopColor: "var(--logo-core)" }} />
          <stop offset="1" style={{ stopColor: "var(--logo-core-edge)" }} />
        </radialGradient>
      </defs>
      <g transform={TILT}>
        <g style={animated ? { transformOrigin: "32px 32px", animation: "spin 60s linear infinite" } : undefined}>
          <path d={ARM_A} fill={`url(#${id}-arm)`} />
          <path d={ARM_B} fill={`url(#${id}-arm)`} />
        </g>
      </g>
      <circle cx="32" cy="32" r="7.5" fill={`url(#${id}-glow)`} />
      <circle cx="32" cy="32" r="4.8" fill={`url(#${id}-core)`} />
      <path d="M53 6.3 Q53 9.5 56.2 9.5 Q53 9.5 53 12.7 Q53 9.5 49.8 9.5 Q53 9.5 53 6.3Z" fill="var(--logo-star)" fillOpacity={1} style={twinkle ? twinkleStyle(0) : undefined} />
      <circle cx="59" cy="21" r="0.9" fill="var(--logo-star)" fillOpacity={0.7} style={twinkle ? twinkleStyle(1) : undefined} />
      <circle cx="44.5" cy="4.5" r="0.7" fill="var(--logo-star)" fillOpacity={0.6} style={twinkle ? twinkleStyle(2) : undefined} />
      <circle cx="7.5" cy="13" r="0.9" fill="var(--logo-star)" fillOpacity={0.55} style={twinkle ? twinkleStyle(3) : undefined} />
      <path d="M11 51.7 Q11 54 13.3 54 Q11 54 11 56.3 Q11 54 8.7 54 Q11 54 11 51.7Z" fill="var(--logo-star)" fillOpacity={0.9} style={twinkle ? twinkleStyle(4) : undefined} />
      <circle cx="22" cy="60" r="0.7" fill="var(--logo-star)" fillOpacity={0.5} style={twinkle ? twinkleStyle(5) : undefined} />
      <circle cx="56.5" cy="50" r="1" fill="var(--logo-star)" fillOpacity={0.6} style={twinkle ? twinkleStyle(6) : undefined} />
      <circle cx="4.5" cy="37" r="0.65" fill="var(--logo-star)" fillOpacity={0.5} style={twinkle ? twinkleStyle(7) : undefined} />
      <path d="M21 6.5 Q21 8 22.5 8 Q21 8 21 9.5 Q21 8 19.5 8 Q21 8 21 6.5Z" fill="var(--logo-star)" fillOpacity={0.75} style={twinkle ? twinkleStyle(8) : undefined} />
    </svg>
  );
}
