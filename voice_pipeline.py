#!/usr/bin/env python3
"""
voice_pipeline.py -- Microphone -> "Jarvis activate" (Vosk) -> VAD -> Speech to text -> Intent

Setup (inside your venv):
    pip install vosk sounddevice numpy torch faster-whisper silero-vad
    sudo apt install espeak-ng

Run:
    python voice_pipeline.py                          # full pipeline from the mic
    python voice_pipeline.py --parse "open firefox"   # test the intent parser only

Flow: say "jarvis activate" -> it replies "Activated" -> then speak your command.
"""
import argparse
import difflib
import json
import os
import queue
import re
import shutil
import subprocess
import time
import urllib.request
import zipfile
from collections import deque
from dataclasses import dataclass, field

# =========================== wake word settings (from wakeword_vosk.py) ===========================
MODEL_NAME = "vosk-model-small-en-us-0.15"
MODEL_URL = f"https://alphacephei.com/vosk/models/{MODEL_NAME}.zip"

SAMPLE_RATE = 16000
BLOCK = 4000             # 250 ms per block
DEVICE = None            # None = system default
COOLDOWN = 2.0           # seconds to ignore after a detection
MIN_RMS = 150            # speech must have been at least this loud in the last ~3 s
MIN_CONF = 0.7           # each word needs at least this confidence (0-1); raise if false triggers
MAX_GAP = 1.0            # max seconds between "jarvis" and "activate"

PHRASE = ["jarvis", "activate"]
MIN_DUR = {"jarvis": 0.25, "activate": 0.45}
VARIANTS = {
    "jarvis": ["jarvis", "jarvas", "jarves"],
    "activate": ["activate"],
}
DECOYS = ["act", "action", "active", "actor", "activity", "actually", "activation"]
USE_GRAMMAR = True
REPLY_TEXT = "Activated"

# =========================== command recording / STT settings ===========================
VAD_FRAME = 512              # Silero VAD needs exactly 512 samples at 16 kHz
VAD_THRESHOLD = 0.5
VAD_END_SILENCE_MS = 700     # silence that ends the command
NO_SPEECH_TIMEOUT = 4.0      # give up if nothing is said after "Activated"
MAX_UTTERANCE = 10.0

WHISPER_MODEL = "base.en"    # use "base" or "small" for Hindi/multilingual
WHISPER_LANG = "en"          # None = auto-detect
# Biases Whisper toward your command words; fixes most "firefox -> fire of the fox" mistakes.
INITIAL_PROMPT = ("Voice commands: open firefox, open terminal, open files, volume up, "
                  "volume down, mute, take a screenshot, scroll down, close window, "
                  "find file, click this, open that. Jarvis bye.")
GOODBYE_TEXT = "Goodbye"

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2:3b"
LLM_TIMEOUT = 180  # allow time for Ollama model loading and inference

APP_ALIASES = {              # spoken name -> command
    "browser": "firefox-esr", "firefox": "firefox-esr",
    "terminal": "qterminal", "files": "thunar", "file manager": "thunar",
    "text editor": "mousepad", "calculator": "galculator",
}

# =========================== intent parser ===========================
@dataclass
class Intent:
    name: str
    slots: dict = field(default_factory=dict)
    text: str = ""
    source: str = "rule"          # "rule" or "llm"
    needs_gaze: bool = False      # fusion engine should resolve 'this'/'that'


DEICTIC = re.compile(r"\b(this|that|these|those|here|there)\b")
TARGET_DEICTIC = re.compile(r"\b(this|that|these|those|here|there|it)\b")
TARGET_VERBS = r"(click|select|open|close|copy|delete|zoom in|zoom in on|read|drag)"


def resolve_app(name):
    """Map a spoken app name to a command, or None if it isn't a known/installed app."""
    name = name.strip()
    if name in APP_ALIASES:
        return APP_ALIASES[name]
    close = difflib.get_close_matches(name, list(APP_ALIASES), n=1, cutoff=0.7)
    if close:
        return APP_ALIASES[close[0]]
    cmd = name.replace(" ", "")
    return cmd if shutil.which(cmd) else None

RULES = [  # (intent, regex, slot builder) -- first match wins
    ("volume_set", r"\bvolume (?:to |at )?(\d{1,3})\b", lambda m: {"level": min(int(m[1]), 100)}),
    ("volume_up", r"\b(volume up|louder|increase (the )?volume|turn it up)\b", None),
    ("volume_down", r"\b(volume down|quieter|decrease (the )?volume|turn it down)\b", None),
    ("mute", r"\b(mute|unmute)\b", lambda m: {"action": m[1]}),
    ("screenshot", r"\b(take a )?screenshot\b", None),
    ("scroll", r"\bscroll (up|down)\b", lambda m: {"direction": m[1]}),
    ("close_window", r"\bclose (the )?(window|tab|app)\b", None),
    ("find_file", r"\b(?:find|search for|look for) (?:the )?(?:file )?(.+)", lambda m: {"query": m[1]}),
    ("open_app", r"\b(?:open|launch|start) (.+)", lambda m: ({"app": a} if (a := resolve_app(m[1])) else None)),
    ("what_time", r"\bwhat(?:'s| is) the time\b|\bwhat time is it\b", None),
    ("stop", r"\b(stop|cancel|never ?mind|go to sleep)\b", None),
]


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9' ]", " ", text.lower()).strip()


def parse_rules(text: str):
    t = normalise(text)
    if not t:
        return None
    m = re.match(rf"^(?:please )?{TARGET_VERBS} (.*)$", t)
    if m and TARGET_DEICTIC.search(m[2]):
        return Intent(f"{m[1].replace(' ', '_')}_target", {"phrase": m[2]}, text, "rule", True)
    for name, pattern, build in RULES:
        m = re.search(pattern, t)
        if m:
            slots = build(m) if build else {}
            if slots is None:      # rule matched but the slot isn't valid (e.g. unknown app)
                continue
            return Intent(name, slots, text, "rule", bool(DEICTIC.search(t)))
    return None


LLM_PROMPT = """You convert a spoken command into JSON for a desktop assistant.
Allowed intents: open_app, find_file, volume_set, volume_up, volume_down, mute,
screenshot, scroll, close_window, what_time, stop, ask_ai.
Use ask_ai for questions or anything else. Reply ONLY with JSON:
{{"intent": "...", "slots": {{}}, "needs_gaze": false}}
Set needs_gaze true if the command refers to "this", "that" or "there".
Command: "{text}"
"""


_llm_warned = False


def parse_llm(text: str):
    global _llm_warned
    body = json.dumps({"model": OLLAMA_MODEL, "prompt": LLM_PROMPT.format(text=text),
                       "stream": False, "format": "json",
                       "options": {"temperature": 0}}).encode()
    req = urllib.request.Request(OLLAMA_URL, body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=LLM_TIMEOUT) as r:
            data = json.loads(json.loads(r.read())["response"])
        return Intent(str(data.get("intent", "ask_ai")), data.get("slots") or {},
                      text, "llm", bool(data.get("needs_gaze", False)))
    except Exception as e:
        if not _llm_warned:
            print(f"[intent] Ollama not reachable ({e}); unmatched commands become ask_ai. "
                  "Start it with: ollama serve")
            _llm_warned = True
        return None


def parse_intent(text: str) -> Intent:
    return (parse_rules(text) or parse_llm(text)
            or Intent("ask_ai", {"query": text}, text, "rule"))


def ask_ollama(question: str) -> str:
    """Send a normal conversational question to Ollama and return its answer."""
    body = json.dumps({
        "model": OLLAMA_MODEL,
        "prompt": (
            "You are Jarvis, a helpful desktop voice assistant. "
            "Answer clearly and naturally. Keep spoken answers reasonably concise.\n\n"
            f"User: {question}\nJarvis:"
        ),
        "stream": False,
        "options": {"temperature": 0.7}
    }).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_URL, body, {"Content-Type": "application/json"}
    )

    try:
        with urllib.request.urlopen(req, timeout=180) as response:
            data = json.loads(response.read().decode("utf-8"))
        answer = data.get("response", "").strip()
        return answer or "I could not generate an answer."
    except Exception as e:
        print(f"[ollama error] {e}")
        return "Sorry, I could not connect to the AI model."


# =========================== wake phrase helpers (from wakeword_vosk.py) ===========================
def speak(text):
    """Say text through the speakers using whichever offline engine is installed."""
    engines = (
        ["espeak-ng", "-s", "150", text],
        ["espeak", "-s", "150", text],
        ["spd-say", "-w", text],
    )
    for cmd in engines:
        if shutil.which(cmd[0]):
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
    print("\n[no speech engine found] install one with: sudo apt install espeak-ng")


def handle_intent(intent: Intent):
    """Handle AI questions. Other desktop actions are not wired up yet."""
    print(f"[intent] {intent.name} | source={intent.source}")

    if intent.name == "ask_ai":
        question = intent.text or intent.slots.get("query", "")
        if not question:
            print("[jarvis] I didn't catch the question.")
            speak("I didn't catch the question.")
            return

        print("[jarvis] Thinking...")
        answer = ask_ollama(question)
        print(f"[jarvis] {answer}")
        speak(answer)
    else:
        # The intent parser recognizes these commands, but their actual
        # desktop actions will be implemented in a later stage.
        message = f"I recognized the {intent.name.replace('_', ' ')} command, but that action is not connected yet."
        print(f"[jarvis] {message}")
        speak(message)


def is_wake_phrase(words):
    """words = list of {'word','conf','start','end'} from a FINAL Vosk result."""
    pos = 0
    prev_end = None
    for target in PHRASE:
        while pos < len(words) and words[pos]["word"] not in VARIANTS[target]:
            pos += 1
        if pos == len(words):
            return False
        w = words[pos]
        if w.get("conf", 1.0) < MIN_CONF:
            return False
        if w["end"] - w["start"] < MIN_DUR[target]:
            return False
        if prev_end is not None and w["start"] - prev_end > MAX_GAP:
            return False
        prev_end = w["end"]
        pos += 1
    return True


BYE_RE = re.compile(r"\b(?:good ?bye|bye)\b|\b(?:jarvis|jairus|jarvas|jarves|service)\W+(?:buy|by)\b",
                    re.I)
WAKE_LEAK_RE = re.compile(r"\b(jarvis|jairus|jarvas|jarves)\b[,.]?", re.I)


def is_bye(text):
    """True if the sentence is 'jarvis bye' / 'bye' / 'goodbye'."""
    return bool(BYE_RE.search(text))


# =========================== pipeline ===========================
class VoicePipeline:
    def __init__(self):
        import numpy as np
        import sounddevice as sd
        import torch
        from faster_whisper import WhisperModel
        from silero_vad import VADIterator, load_silero_vad
        from vosk import KaldiRecognizer, Model, SetLogLevel

        self.np, self.sd, self.torch = np, sd, torch
        SetLogLevel(-1)

        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(base_dir, MODEL_NAME)
        if not os.path.isdir(model_dir):
            zip_path = model_dir + ".zip"
            print(f"Downloading {MODEL_NAME} (~40 MB)...")
            urllib.request.urlretrieve(MODEL_URL, zip_path)
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(base_dir)
            os.remove(zip_path)

        print("[init] loading models...")
        vosk_model = Model(model_dir)
        if USE_GRAMMAR:
            grammar = json.dumps(
                [" ".join(PHRASE), PHRASE[0], PHRASE[1]]
                + DECOYS
                + [f"{PHRASE[0]} {d}" for d in DECOYS]
                + ["[unk]"]
            )
            self.rec = KaldiRecognizer(vosk_model, SAMPLE_RATE, grammar)
        else:
            self.rec = KaldiRecognizer(vosk_model, SAMPLE_RATE)
        self.rec.SetWords(True)

        self.vad = VADIterator(load_silero_vad(), threshold=VAD_THRESHOLD,
                               sampling_rate=SAMPLE_RATE,
                               min_silence_duration_ms=VAD_END_SILENCE_MS,
                               speech_pad_ms=100)
        self.stt = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")

        self.q = queue.Queue(maxsize=100)
        self.recent_rms = deque(maxlen=12)   # about 3 seconds of loudness history
        self.last_detect = 0.0

    # -- microphone --
    def _callback(self, indata, frames, time_info, status):
        if status:
            print(f"\n[audio status] {status}")
        try:
            self.q.put_nowait(bytes(indata))
        except queue.Full:
            pass

    def _drain(self):
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break

    def _rms(self, data):
        a = self.np.frombuffer(data, dtype=self.np.int16).astype(self.np.float32)
        return float(self.np.sqrt(self.np.mean(a ** 2)))

    # -- stage 1+2: "Jarvis activate" via Vosk --
    def wait_for_wake(self):
        json_loads = json.loads
        while True:
            data = self.q.get()
            rms = self._rms(data)
            self.recent_rms.append(rms)

            if self.rec.AcceptWaveform(data):
                res = json_loads(self.rec.Result())
                text, words = res.get("text", ""), res.get("result", [])
                if text:
                    detail = ", ".join(
                        f"{w['word']} (conf {w.get('conf', 0):.2f}, {w['end'] - w['start']:.2f}s)"
                        for w in words)
                    print(f"\n[heard] {detail}")
                if (is_wake_phrase(words) and max(self.recent_rms) >= MIN_RMS
                        and time.time() - self.last_detect > COOLDOWN):
                    return text
            else:
                partial = json_loads(self.rec.PartialResult()).get("partial", "")
                print(f"\rRMS: {rms:6.0f} | hearing: {(partial or '...')[:40]:<40}",
                      end="", flush=True)

    # -- stage 3: record one command, Silero VAD decides when it ends --
    def record_command(self, wait_forever=False):
        np, torch = self.np, self.torch
        self.vad.reset_states()
        audio, buf, started = [], np.zeros(0, np.int16), False
        t0 = time.time()
        while True:
            try:
                buf = np.concatenate([buf, np.frombuffer(self.q.get(timeout=0.5), np.int16)])
            except queue.Empty:
                pass
            while len(buf) >= VAD_FRAME:
                chunk, buf = buf[:VAD_FRAME], buf[VAD_FRAME:]
                audio.append(chunk)
                ev = self.vad(torch.from_numpy(chunk.astype(np.float32) / 32768.0))
                if ev and "start" in ev:
                    started = True
                if ev and "end" in ev and started:
                    return np.concatenate(audio)
                if not started:
                    audio = audio[-12:]        # keep ~0.4 s pre-roll only
            if not wait_forever:
                elapsed = time.time() - t0
                if not started and elapsed > NO_SPEECH_TIMEOUT:
                    return None
                if elapsed > MAX_UTTERANCE:
                    return np.concatenate(audio) if started else None
            elif started and time.time() - t0 > 60 and len(audio) > MAX_UTTERANCE * SAMPLE_RATE / VAD_FRAME:
                return np.concatenate(audio)   # safety cap on one very long utterance

    # -- stage 4: speech to text (raw text) --
    def transcribe(self, audio):
        pcm = audio.astype(self.np.float32) / 32768.0
        segments, _ = self.stt.transcribe(pcm, language=WHISPER_LANG, beam_size=5,
                                          initial_prompt=INITIAL_PROMPT,
                                          vad_filter=False,
                                          condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segments).strip()

    def _reset_wake(self):
        self._drain()
        self.rec.Reset()
        self.recent_rms.clear()
        self.last_detect = time.time()   # cooldown starts after the cycle ends

    # -- active session: keeps listening for commands until "jarvis bye" --
    def active_session(self, on_intent):
        print("[active] Session ON. Speak commands. Say 'jarvis bye' to end.\n")
        while True:
            audio = self.record_command(wait_forever=True)
            if audio is None:
                continue
            t = time.time()
            raw = self.transcribe(audio)
            if not raw:
                continue
            print(f"[stt] \"{raw}\"  ({time.time() - t:.1f}s)")
            if is_bye(raw):
                print(">>> JARVIS DEACTIVATED (bye)")
                speak(GOODBYE_TEXT)
                return
            text = WAKE_LEAK_RE.sub("", raw).strip()
            if text:
                on_intent(parse_intent(text))      # hand off to fusion engine here

    # -- main loop --
    def run(self, on_intent=print):
        with self.sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=BLOCK, dtype="int16",
                                    channels=1, device=DEVICE, callback=self._callback):
            print(f"Listening for '{' '.join(PHRASE)}'  (Ctrl+C to stop)\n")
            while True:
                heard = self.wait_for_wake()
                print(f"\n>>> JARVIS ACTIVATED! (heard: '{heard}')")
                speak(REPLY_TEXT)          # blocks until the reply finishes playing
                self._drain()              # drop audio captured while speaking
                self.active_session(on_intent)
                self._reset_wake()         # back to waiting for "jarvis activate"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parse", help="parse one text command and exit (no mic needed)")
    args = ap.parse_args()
    if args.parse:
        print(parse_intent(args.parse))
    else:
        try:
            VoicePipeline().run(on_intent=handle_intent)
        except KeyboardInterrupt:
            print("\nStopped.")