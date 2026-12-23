// One shared loader for the surf game page, so opening Settings can start the download early
// and the route reuses the same download instead of starting another.
let page: ReturnType<typeof importPage> | undefined;
const importPage = () => import("@/pages/SurfPage");

export function loadSurfPage() {
  page ??= importPage().catch((e) => {
    page = undefined; // let the next try download again (e.g. after a network blip)
    throw e;
  });
  return page;
}
