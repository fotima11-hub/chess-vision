"""FastAPI WebSocket server for the Chess Vision AI Assistant web interface."""

from __future__ import annotations

import asyncio
import json
from typing import Optional

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from game_session import GameSession, list_available_cameras

app = FastAPI(title="Chess Vision AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_session: Optional[GameSession] = None


@app.get("/")
def health():
    return {"status": "ok", "service": "chess-vision-ai"}


@app.get("/cameras")
def cameras():
    available = list_available_cameras(max_index=10)
    return {
        "cameras": [
            {"index": idx, "label": f"Camera {idx}"}
            for idx in available
        ]
    }


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    global _session

    camera_param = ws.query_params.get("camera", "0")
    try:
        camera_index = int(camera_param)
    except ValueError:
        camera_index = 0

    await ws.accept()

    # Stop previous session (only one at a time)
    if _session is not None:
        _session.stop()

    _session = GameSession(camera=camera_index)
    _session.start()

    async def sender():
        """Push frames to browser at ~20 FPS."""
        while True:
            data = _session.get_latest()
            if data:
                try:
                    await ws.send_text(json.dumps({"type": "frame", **data}))
                except Exception:
                    break
            await asyncio.sleep(0.05)

    async def receiver():
        """Handle commands from browser."""
        async for raw in ws.iter_text():
            try:
                msg = json.loads(raw)
                t   = msg.get("type", "")
                if   t == "set_side":         _session.set_side(msg.get("side", "white"))
                elif t == "hint":             _session.cmd_hint()
                elif t == "reset":            _session.cmd_reset()
                elif t == "clear_hint":       _session.cmd_clear_hint()
                elif t == "confirm_position": _session.cmd_confirm(msg.get("turn", "white"))
                elif t == "fresh_start":      _session.cmd_fresh_start()
                elif t == "recalibrate":      _session.cmd_recalibrate()
            except Exception as e:
                print(f"WS command error: {e}")

    try:
        await asyncio.gather(sender(), receiver())
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        if _session:
            _session.stop()
            _session = None


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001, log_level="info")
