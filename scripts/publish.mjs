import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";

const { version } = JSON.parse(readFileSync("package.json", "utf8"));

// npm requires a manual first publication before a package can trust OIDC.
// Resume a partial release only when the existing tarball is byte-identical.
for (const name of ["opencode-vctx", "pi-vctx"]) {
  const tarball = `./${name}-${version}.tgz`;
  const integrity = "sha512-" + createHash("sha512").update(readFileSync(tarball)).digest("base64");
  const response = await fetch(`https://registry.npmjs.org/${name}/${version}`);
  if (response.status === 404) {
    execFileSync("npm", ["publish", tarball, "--access", "public", "--provenance", "--ignore-scripts"], { stdio: "inherit" });
    continue;
  }
  if (!response.ok) throw new Error(`Registry lookup for ${name} failed: HTTP ${response.status}`);
  const published = await response.json();
  if (published.dist.integrity !== integrity) {
    throw new Error(`${name}@${version} is already published with different contents`);
  }
  console.log(`Verified existing ${name}@${version} against the release tarball.`);
}
