"""Non-blocking text-to-speech engine.

Why not pyttsx3?
  pyttsx3/SAPI5 relies on Windows COM message dispatch.  When cv2.waitKey()
  is running in the main thread it competes for the same Win32 message queue,
  causing speech to silently fail or freeze.

Solution: keep a persistent PowerShell subprocess that owns its own COM
  apartment and uses System.Speech.Synthesis.  We feed it one line per
  utterance over stdin.  SpeakAsyncCancelAll() before each new Speak() means
  the latest hint always takes priority — stale announcements are cancelled.
"""

from __future__ import annotations

import logging
import subprocess
import threading
from typing import Optional

logger = logging.getLogger(__name__)

# Rate in System.Speech is -10 (slowest) … 0 (normal) … +10 (fastest)
# Map "words per minute" hint to a reasonable System.Speech rate.
def _wpm_to_rate(wpm: int) -> int:
    if wpm <= 120: return -2
    if wpm <= 150: return  0
    if wpm <= 180: return  2
    return 3

_PS_SCRIPT = r"""
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.Rate   = {rate}
$synth.Volume = {volume}
$voices = $synth.GetInstalledVoices()
foreach ($pref in @('en-US','en-GB','en')) {{
    foreach ($v in $voices) {{
        if ($v.VoiceInfo.Culture.Name -like "$pref*") {{
            $synth.SelectVoice($v.VoiceInfo.Name)
            break
        }}
    }}
}}
[Console]::Error.WriteLine("TTS ready: " + $synth.Voice.Name)
while ($true) {{
    $line = [System.Console]::ReadLine()
    if ($null -eq $line -or $line -eq '__EXIT__') {{ break }}
    $synth.SpeakAsyncCancelAll()
    $synth.SpeakAsync($line) | Out-Null
}}
$synth.SpeakAsyncCancelAll()
$synth.Dispose()
"""


class TTSEngine:
    """Speaks text via a persistent PowerShell / System.Speech subprocess."""

    def __init__(self, rate: int = 160, volume: int = 100) -> None:
        self._wpm    = rate
        self._volume = max(0, min(100, volume))
        self._proc:  Optional[subprocess.Popen] = None
        self._lock   = threading.Lock()

    # ── lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> bool:
        script = _PS_SCRIPT.format(
            rate   = _wpm_to_rate(self._wpm),
            volume = self._volume,
        )
        try:
            self._proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", "-"],
                stdin  = subprocess.PIPE,
                stdout = subprocess.DEVNULL,
                stderr = subprocess.PIPE,
                text   = True,
                bufsize= 1,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            # Send the initialisation script
            self._proc.stdin.write(script + "\n")
            self._proc.stdin.flush()
        except Exception as exc:
            logger.warning("TTS subprocess failed to start: %s", exc)
            return False

        # Read the "TTS ready: <voice>" confirmation line from stderr
        ready_line = self._proc.stderr.readline()
        if "TTS ready" in ready_line:
            logger.info("TTS: %s", ready_line.strip())
            return True

        logger.warning("TTS: unexpected startup output: %r", ready_line)
        return True   # proceed anyway — speech may still work

    def stop(self) -> None:
        if self._proc and self._proc.poll() is None:
            try:
                with self._lock:
                    self._proc.stdin.write("__EXIT__\n")
                    self._proc.stdin.flush()
                self._proc.wait(timeout=2.0)
            except Exception:
                self._proc.kill()

    def say(self, text: str) -> None:
        """Send *text* to the subprocess.  Cancels any currently playing speech."""
        if self._proc is None or self._proc.poll() is not None:
            return
        # Sanitise: strip characters that could break the PowerShell string
        safe = text.replace('"', "'").replace('\n', ' ').replace('\r', '')
        try:
            with self._lock:
                self._proc.stdin.write(safe + "\n")
                self._proc.stdin.flush()
        except Exception as exc:
            logger.error("TTS write error: %s", exc)

    def __enter__(self) -> "TTSEngine":
        self.start()
        return self

    def __exit__(self, *_) -> None:
        self.stop()


class NullTTS:
    """Silent no-op used when TTS is unavailable."""

    def start(self) -> bool:          return False
    def stop(self)  -> None:          pass
    def say(self, text: str) -> None: logger.debug("TTS (null): %s", text)
    def __enter__(self) -> "NullTTS": return self
    def __exit__(self, *_) -> None:   pass


def create_tts(rate: int = 160, volume: int = 100) -> TTSEngine | NullTTS:
    """Create and start a TTS engine; silently falls back to NullTTS."""
    engine = TTSEngine(rate=rate, volume=volume)
    if not engine.start():
        logger.warning("TTS unavailable — continuing without audio.")
        return NullTTS()
    return engine
