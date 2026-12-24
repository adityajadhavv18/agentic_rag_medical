// Types for the surf game (plain JS, copied in from RAGS/surf_game by `npm run sync:surf`).
export function mountSurf(
  host: HTMLElement,
  options?: { onExit?: () => void; night?: boolean },
): {
  /** True once the sky has finished painting and the world starts fading in. */
  ready(): boolean;
  dispose(): void;
};
