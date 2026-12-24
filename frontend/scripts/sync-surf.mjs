/** Copies the surf game's source (RAGS/surf_game/src) into src/surf so Andromeda ships it. Run after changing the game: npm run sync:surf */
import { cpSync, existsSync, rmSync } from "node:fs";
import { join } from "node:path";

const from = join(import.meta.dirname, "../../../surf_game/src");
const to = join(import.meta.dirname, "../src/surf");
if (!existsSync(from)) throw new Error(`Surf game not found at ${from}`);
for (const f of ["audio.js", "game.js", "land.js", "night.js", "noise.js", "shaders.js", "surfer.js", "ui.js", "world.js"]) {
  rmSync(join(to, f), { force: true });
  cpSync(join(from, f), join(to, f));
}
console.log("Surf game copied into src/surf");
