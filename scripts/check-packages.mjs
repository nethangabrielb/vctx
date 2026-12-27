import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";

const { version } = JSON.parse(readFileSync("package.json", "utf8"));
const installs = {
  "pi-vctx": "pi install npm:pi-vctx",
  "opencode-vctx": "opencode plugin add opencode-vctx",
};

for (const [name, install] of Object.entries(installs)) {
  const archive = `${name}-${version}.tgz`;
  const source = `packages/${name}/README.md`;
  const readme = execFileSync("tar", ["-xOzf", archive, "package/README.md"]);
  if (!readme.equals(readFileSync(source))) {
    throw new Error(`${archive}: package/README.md does not match ${source}`);
  }
  const lines = readme.toString("utf8").split(/\r?\n/);
  const commands = Object.values(installs).filter(command => lines.includes(command));
  if (commands.length !== 1 || commands[0] !== install) {
    throw new Error(`${source} must give installation instructions for ${name} only`);
  }
  console.log(`Verified ${archive}: package/README.md matches ${source}`);
}
