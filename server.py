import json
import os
import re
import subprocess
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

STOP_WORDS = {
    "write", "me", "a", "an", "the", "short", "text", "paragraph",
    "article", "essay", "about", "on", "of", "for", "please", "tell",
    "explain", "give", "city",
}

AR_TO_EN = {
    "الفضاء": "space",
    "فضاء": "space",
    "الثقوب": "black hole",
    "السوداء": "black hole",
    "الذكاء": "artificial intelligence",
    "الاصطناعي": "artificial intelligence",
    "الكم": "quantum",
    "الشبكات": "network",
    "الروبوتات": "robot",
    "الطائف": "taif",
    "الطايف": "taif",
    "الرياض": "riyadh",
}

ROOT = Path(__file__).resolve().parent
WEB_INDEX = ROOT / "web" / "index.html"
CORPUS_FILE = ROOT / "data" / "corpus.txt"
ENGINE_BIN = ROOT / ("nexus_engine.exe" if os.name == "nt" else "nexus_engine")
ENGINE_SRC = ROOT / "src" / "nexus_engine.cpp"


def extract_seed(prompt: str, corpus: str) -> str:
    clean_prompt = prompt.strip().lower()
    for ar, en in AR_TO_EN.items():
        if ar in clean_prompt:
            clean_prompt += " " + en

    words = [w for w in re.findall(r"[a-z0-9]+", clean_prompt) if w not in STOP_WORDS]
    sentences = [s.strip().lower() for s in re.split(r"[.\n]+", corpus) if len(s.strip()) > 12]

    for w in words:
        for s in sentences:
            if w in s:
                parts = s.split()
                return " ".join(parts[:3]) + " "

    if sentences:
        parts = sentences[0].split()
        return " ".join(parts[:3]) + " "
    return clean_prompt or "the "


def ensure_engine_built() -> None:
    if ENGINE_BIN.exists():
        return
    env = os.environ.copy()
    if os.name == "nt" and Path(r"C:\msys64\ucrt64\bin").exists():
        env["PATH"] = r"C:\msys64\ucrt64\bin;" + env.get("PATH", "")
    cmd = ["g++", "-std=c++20", "-O2", str(ENGINE_SRC), "-o", str(ENGINE_BIN)]
    subprocess.run(cmd, check=True, env=env)


def fetch_wikipedia_summary(topic: str) -> dict:
    clean = re.sub(r"\s+", " ", topic.strip())
    if not clean:
        return {"ok": False, "error": "Enter a topic first."}
    slug = urllib.parse.quote(clean.replace(" ", "_"), safe="")
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "mini-predict-ai/1.0 (local educational demo)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception as exc:
        return {"ok": False, "error": f"Could not fetch topic: {exc}"}

    extract = payload.get("extract", "")
    ascii_text = re.sub(r"[^a-zA-Z0-9 .,;:'\-()]", " ", extract).lower()
    ascii_text = re.sub(r"\s+", " ", ascii_text).strip()
    if len(ascii_text) < 40:
        return {"ok": False, "error": "Topic summary was too short."}

    CORPUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    CORPUS_FILE.write_text(ascii_text[:700] + "\n", encoding="utf-8")
    return {
        "ok": True,
        "title": payload.get("title", clean),
        "extract": ascii_text[:700],
        "source_url": payload.get("content_urls", {}).get("desktop", {}).get("page", ""),
    }


class NexusHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/index.html"):
            html = WEB_INDEX.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        if self.path == "/api/corpus":
            text = CORPUS_FILE.read_text(encoding="utf-8") if CORPUS_FILE.exists() else ""
            self._send_json(200, {"corpus": text})
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8", errors="ignore")
        try:
            data = json.loads(body) if body else {}
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON"})
            return

        if self.path == "/api/fetch":
            topic = str(data.get("topic", ""))
            result = fetch_wikipedia_summary(topic)
            self._send_json(200 if result.get("ok") else 400, result)
            return

        if self.path == "/api/predict":
            ensure_engine_built()
            prompt = str(data.get("prompt", "orbital "))
            temp = float(data.get("temperature", 0.45))
            top_k = int(data.get("top_k", 4))
            epochs = max(40, min(220, int(data.get("epochs", 110))))
            custom_corpus = data.get("corpus")
            if isinstance(custom_corpus, str) and len(custom_corpus.strip()) >= 40:
                CORPUS_FILE.parent.mkdir(parents=True, exist_ok=True)
                CORPUS_FILE.write_text(custom_corpus.strip()[:700] + "\n", encoding="utf-8")

            corpus_text = CORPUS_FILE.read_text(encoding="utf-8", errors="ignore") if CORPUS_FILE.exists() else ""
            prompt = extract_seed(prompt, corpus_text)
            cmd = [
                str(ENGINE_BIN),
                "--corpus", str(CORPUS_FILE),
                "--prompt", prompt,
                "--temp", f"{temp:.2f}",
                "--topk", str(top_k),
                "--epochs", str(epochs),
                "--json",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT), timeout=30)
            if proc.returncode != 0:
                self._send_json(500, {"error": proc.stderr or "Engine failed"})
                return
            self._send_json(200, json.loads(proc.stdout.strip()))
            return

        self._send_json(404, {"error": "Not found"})


if __name__ == "__main__":
    ensure_engine_built()
    host, port = "127.0.0.1", 8080
    print(f"mini-predict-ai running at http://{host}:{port}")
    ThreadingHTTPServer((host, port), NexusHandler).serve_forever()
