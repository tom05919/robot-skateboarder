// A small server for the page, its data, and the frames it sends back.
import { createServer } from "../site/node_modules/vite/dist/node/index.js";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url)), site = path.join(here, "../site"), pack = (x) => path.join(site, "node_modules", x);

export async function serve(port, onFrame) {
  const server = await createServer({
    root: here, configFile: false, logLevel: "error", server: { port, strictPort: true, host: "127.0.0.1", hmr: false, fs: { allow: [path.join(here, "..")] } },
    resolve: { alias: [{ find: "@site", replacement: path.join(site, "src") }, { find: /^three$/, replacement: pack("three/build/three.module.js") }, { find: "@fontsource-variable", replacement: pack("@fontsource-variable") }] },
    plugins: [{ name: "video", configureServer(s) {
      s.middlewares.use((req, res, next) => {
        const url = new URL(req.url, "http://x"), send = (f) => fs.existsSync(f) ? fs.createReadStream(f).pipe(res) : ((res.statusCode = 404), res.end());
        if (url.pathname.startsWith("/data/")) return send(path.join(here, "data", path.basename(url.pathname)));
        if (url.pathname.startsWith("/site/")) return send(path.join(site, "public/data", path.basename(url.pathname)));
        if (req.method !== "POST") return next();
        const parts = [];
        req.on("data", (d) => parts.push(d));
        req.on("end", async () => (await onFrame(url.pathname.slice(1), url.searchParams, Buffer.concat(parts)), res.end("ok")));
      });
    } }],
  });
  await server.listen();
  return server;
}
