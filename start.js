const { spawn } = require("node:child_process");
const http = require("node:http");

function checkUrl(url, timeoutMs = 1000) {
  return new Promise(resolve => {
    const req = http.get(url, res => {
      res.resume();
      resolve(res.statusCode >= 200 && res.statusCode < 500);
    });
    req.setTimeout(timeoutMs, () => req.destroy());
    req.on("error", () => resolve(false));
  });
}

function run(name, command, args, cwd) {
  const child = spawn(command, args, { cwd, stdio: "inherit", shell: false });
  child.on("exit", code => {
    if (code !== 0) console.log(`${name} stopped with code ${code}`);
  });
  return child;
}

async function main() {
  const root = __dirname;
  const target = (process.argv[2] || "both").toLowerCase();

  if (!["frontend", "backend", "both"].includes(target)) {
    console.error("Use: npm start frontend | npm start backend | npm start");
    process.exit(1);
  }

  if (target === "backend" || target === "both") {
    if (await checkUrl("http://127.0.0.1:8002/health")) {
      console.log("Backend already running at http://127.0.0.1:8002");
    } else {
      run("backend", `${root}\\backend\\.venv\\Scripts\\python.exe`,
        ["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8002"],
        `${root}\\backend`);
    }
  }

  if (target === "frontend" || target === "both") {
    if (await checkUrl("http://127.0.0.1:5173/")) {
      console.log("Frontend already running at http://127.0.0.1:5173");
    } else {
      run("frontend", process.execPath,
        ["node_modules/vite/bin/vite.js", "--host", "127.0.0.1"],
        `${root}\\frontend`);
    }
  }
}

main();
