// Serves the install scripts at lumi.lumilio.org and proxies release files
// from GitHub, cached at the edge, so one address works everywhere.

import installSh from "../install.sh";
import installPs1 from "../install.ps1";

const REPO = "EdwinZhanCN/lumi";
const TAG = /^v\d+\.\d+\.\d+(?:-[0-9A-Za-z.]+)?$/;
const ASSET = /^lumi-[A-Za-z0-9_.-]+\.(?:tar\.gz|zip)(?:\.sha256)?$|^SHA256SUMS$/;
const LATEST_TTL = 300;
const ASSET_TTL = 60 * 60 * 24 * 30;

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    if (request.method !== "GET" && request.method !== "HEAD") {
      return text("method not allowed\n", 405);
    }
    const path = url.pathname;
    if (path === "/install.sh") {
      return text(installSh, 200, "text/x-shellscript; charset=utf-8");
    }
    if (path === "/install.ps1") {
      return text(installPs1, 200, "text/plain; charset=utf-8");
    }
    if (path === "/latest") {
      const tag = await latest(ctx);
      return tag ? text(`${tag}\n`, 200) : text("no release yet\n", 404);
    }
    const download = path.match(/^\/download\/([^/]+)\/([^/]+)$/);
    if (download) {
      let [, tag, asset] = download;
      if (tag === "latest") {
        tag = await latest(ctx);
        if (!tag) return text("no release yet\n", 404);
        return Response.redirect(`${url.origin}/download/${tag}/${asset}`, 302);
      }
      if (!TAG.test(tag) || !ASSET.test(asset)) return text("not found\n", 404);
      return proxy(request, ctx, `https://github.com/${REPO}/releases/download/${tag}/${asset}`);
    }
    if (path === "/") {
      return Response.redirect(`https://github.com/${REPO}`, 302);
    }
    return text("not found\n", 404);
  },
};

function text(body, status, type = "text/plain; charset=utf-8") {
  return new Response(body, {
    status,
    headers: { "content-type": type, "cache-control": "no-cache" },
  });
}

/// The tag of the latest release, from GitHub's redirect rather than its
/// rate-limited API.
async function latest(ctx) {
  const key = new Request("https://lumi.lumilio.org/__latest");
  const cache = caches.default;
  const hit = await cache.match(key);
  if (hit) return (await hit.text()).trim();
  const response = await fetch(`https://github.com/${REPO}/releases/latest`, {
    redirect: "manual",
    headers: { "user-agent": "lumi-installer" },
  });
  const location = response.headers.get("location") || "";
  const tag = location.match(/\/releases\/tag\/([^/?#]+)$/)?.[1];
  if (!tag || !TAG.test(tag)) return null;
  ctx.waitUntil(
    cache.put(key, new Response(tag, { headers: { "cache-control": `max-age=${LATEST_TTL}` } })),
  );
  return tag;
}

/// A release file. Tagged files never change, so they stay cached a month.
async function proxy(request, ctx, upstream) {
  const cache = caches.default;
  const key = new Request(new URL(request.url).toString());
  const hit = await cache.match(key);
  if (hit) return request.method === "HEAD" ? new Response(null, hit) : hit;
  const response = await fetch(upstream, { headers: { "user-agent": "lumi-installer" } });
  if (!response.ok) return text("not found\n", response.status === 404 ? 404 : 502);
  const headers = new Headers({
    "content-type": response.headers.get("content-type") || "application/octet-stream",
    "cache-control": `public, max-age=${ASSET_TTL}, immutable`,
  });
  const length = response.headers.get("content-length");
  if (length) headers.set("content-length", length);
  const [body, copy] = response.body.tee();
  ctx.waitUntil(cache.put(key, new Response(copy, { headers })));
  return new Response(request.method === "HEAD" ? null : body, { headers });
}
