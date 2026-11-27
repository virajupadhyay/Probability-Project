/**
 * Cloudflare Worker entrypoint for Reliability and Failure Predictor.
 * Serves gzipped static assets stored in the ASSETS_KV namespace,
 * decompressing transparently when a client does not advertise gzip support.
 */

const ASSET_MAP = {
  "/": { key: "index.html.gz", type: "text/html; charset=utf-8", gzipped: true, cache: "public, max-age=300" },
  "/index.html": { key: "index.html.gz", type: "text/html; charset=utf-8", gzipped: true, cache: "public, max-age=300" },
  "/data.json": { key: "data.json.gz", type: "application/json; charset=utf-8", gzipped: true, cache: "public, max-age=3600" },
  "/figures/logo_banner.webp": { key: "figures/logo_banner.webp", type: "image/webp", gzipped: false, cache: "public, max-age=86400" },
  "/figures/logo_mark.webp": { key: "figures/logo_mark.webp", type: "image/webp", gzipped: false, cache: "public, max-age=86400" },
};

export default {
  async fetch(request, env) {
    if (request.method !== "GET" && request.method !== "HEAD") {
      return new Response("Method Not Allowed", { status: 405 });
    }

    const url = new URL(request.url);
    const asset = ASSET_MAP[url.pathname] || ASSET_MAP["/"];
    const body = await env.ASSETS_KV.get(asset.key, { type: "stream" });

    if (!body) {
      return new Response("Asset not found", { status: 404 });
    }

    const headers = new Headers({
      "Content-Type": asset.type,
      "Cache-Control": asset.cache,
      "X-Content-Type-Options": "nosniff",
    });

    if (!asset.gzipped) {
      if (request.method === "HEAD") {
        await body.cancel();
        return new Response(null, { status: 200, headers });
      }
      return new Response(body, { status: 200, headers });
    }

    if (request.method === "HEAD") {
      await body.cancel();
      return new Response(null, { status: 200, headers });
    }

    // Decompress KV-stored .gz assets so Cloudflare edge handles client Content-Encoding cleanly.
    const decompressed = body.pipeThrough(new DecompressionStream("gzip"));
    return new Response(decompressed, { status: 200, headers });
  },
};
