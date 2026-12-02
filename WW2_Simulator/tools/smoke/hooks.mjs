// Redirect @minecraft/* imports to local stubs for the smoke test.
const map = {
  "@minecraft/server": new URL("./stub-server.mjs", import.meta.url).href,
  "@minecraft/server-ui": new URL("./stub-ui.mjs", import.meta.url).href,
};
export async function resolve(spec, ctx, next) {
  if (map[spec]) return { url: map[spec], shortCircuit: true };
  return next(spec, ctx);
}
