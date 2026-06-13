'use client'

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useChessSocket } from '@/lib/useChessSocket'
import SideSelector from '@/components/SideSelector'
import PositionConfirm from '@/components/PositionConfirm'
import HUD from '@/components/HUD'

export default function Home() {
  const [cameraIndex, setCameraIndex] = useState<number | null>(null)
  const [cameraConfirmed, setCameraConfirmed] = useState(false)
  const [cameras, setCameras] = useState<Array<{ index: number; label: string }>>([])
  const [cameraLoadError, setCameraLoadError] = useState(false)
  const wsUrl = useMemo(
    () => (cameraIndex !== null ? `ws://localhost:8001/ws?camera=${cameraIndex}` : null),
    [cameraIndex],
  )
  const { frame, connected, send, start: wsStart, stop: wsStop, micActive, setMicActive, lastTtsText, micGranted, micEnabled, setMicEnabled, requestMicrophoneAccess } = useChessSocket(wsUrl)
  const [sideChosen, setSideChosen] = useState(false)
  const containerRef = useRef<HTMLDivElement>(null)

  const phase = frame?.state?.phase

  useEffect(() => {
    let mounted = true
    const controller = new AbortController()

    fetch('http://localhost:8001/cameras', { signal: controller.signal })
      .then((res) => {
        if (!res.ok) throw new Error('Camera list failed')
        return res.json()
      })
      .then((data) => {
        if (!mounted) return
        const list = Array.isArray(data?.cameras) ? data.cameras : []
        setCameras(list)
        setCameraLoadError(false)
      })
      .catch(() => {
        if (!mounted) return
        setCameraLoadError(true)
      })

    return () => {
      mounted = false
      controller.abort()
    }
  }, [])

  // ── side selection ─────────────────────────────────────────────────────────
  const handleSelectSide = useCallback((side: 'white' | 'black') => {
    setSideChosen(true)
    send({ type: 'set_side', side })
  }, [send])

  // ── keyboard shortcuts ─────────────────────────────────────────────────────
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!sideChosen) return
      const k = e.key.toLowerCase()

      if (phase === 'confirming') {
        if (k === 'w')       send({ type: 'confirm_position', turn: 'white' })
        if (k === 'b')       send({ type: 'confirm_position', turn: 'black' })
        if (k === ' ')       send({ type: 'confirm_position',
                                    turn: frame?.state?.turn ?? 'white' })
        if (k === 'r')       send({ type: 'fresh_start' })
        return
      }

      if (phase === 'playing' || phase === 'game_over') {
        if (k === 'h')       send({ type: 'hint' })
        if (k === 'r')       send({ type: 'reset' })
        if (k === 'c')       send({ type: 'recalibrate' })
        if (k === 'escape')  send({ type: 'clear_hint' })
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [phase, sideChosen, send, frame?.state?.turn])

  // ── voice commands (Web Speech API) ────────────────────────────────────
  useEffect(() => {
    if (typeof window === 'undefined' || !micGranted || !micEnabled) return
    // @ts-ignore
    const SpeechRecognition = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition
    if (!SpeechRecognition) return

    const recog = new SpeechRecognition()
    recog.continuous = true
    recog.interimResults = false
    recog.lang = 'en-US'

    recog.onresult = (ev: any) => {
      try {
        const last = ev.results.length - 1
        const raw = ev.results[last][0].transcript.trim()
        const text = raw.toLowerCase()
        console.debug('[VOICE] heard:', raw)
        setMicActive(true)
        setTimeout(() => setMicActive(false), 500)  // briefly show active status

        // Tokenize and simple normalization
        const tokens = text.split(/[^a-z0-9]+/).filter(Boolean)
        if (tokens.length === 0) return

        const has = (words: string[]) => words.some(w => tokens.includes(w))

        // Confirm (optionally with color)
        if (has(['confirm', 'ok', 'okay']) || tokens.includes('confirm')) {
          // check for color/side in phrase
          const turn = tokens.includes('black') ? 'black' : tokens.includes('white') ? 'white' : (frame?.state?.turn ?? 'white')
          console.log('[VOICE] → confirm_position', turn)
          send({ type: 'confirm_position', turn })
          return
        }

        // Hint requests
        if (has(['hint', 'help', 'advice', 'suggestion', 'suggest'])) {
          console.log('[VOICE] → hint')
          send({ type: 'hint' })
          return
        }

        // Corners / recalibrate
        if (has(['corner', 'corners', 'calibrate', 'recalibrate', 'detect'])) {
          console.log('[VOICE] → recalibrate')
          send({ type: 'recalibrate' })
          return
        }

        // Reset / fresh start
        if (has(['reset', 'restart', 'new', 'fresh'])) {
          console.log('[VOICE] → reset')
          send({ type: 'reset' })
          return
        }

        // Clear hints
        if (has(['clear', 'clearhint', 'clear hint', 'cancel'])) {
          console.log('[VOICE] → clear_hint')
          send({ type: 'clear_hint' })
          return
        }

        // Start / Stop controls for the session
        if (tokens.length === 1 && tokens[0] === 'stop') {
          console.log('[VOICE] → stop (close websocket)')
          wsStop()
          return
        }
        if (tokens.length === 1 && tokens[0] === 'start') {
          console.log('[VOICE] → start (open websocket)')
          wsStart()
          return
        }

        // Fallback: simple contains checks for single keywords
        if (text.includes('hint')) { console.log('[VOICE] → hint (fallback)'); send({ type: 'hint' }); return }
        if (text.includes('corner')) { console.log('[VOICE] → recalibrate (fallback)'); send({ type: 'recalibrate' }); return }
        if (text.includes('reset')) { console.log('[VOICE] → reset (fallback)'); send({ type: 'reset' }); return }
        if (text.includes('clear')) { console.log('[VOICE] → clear_hint (fallback)'); send({ type: 'clear_hint' }); return }
      } catch (e) {
        console.error('[VOICE] error:', e)
      }
    }

    recog.onerror = (e: any) => {
      console.debug('[VOICE] error event:', e)
      // try to restart on transient errors
      try { recog.stop() } catch (e) {}
      setTimeout(() => { try { recog.start() } catch (e) {} }, 1000)
    }

    recog.onend = () => {
      console.debug('[VOICE] ended, restarting...')
      // keep it running
      try { recog.start() } catch (e) {}
    }

    try { recog.start() } catch (e) {
      console.debug('[VOICE] start failed', e)
    }

    return () => {
      try { recog.onresult = null; recog.onend = null; recog.onerror = null; recog.stop() } catch (e) {}
    }
  }, [send, wsStart, wsStop, frame?.state?.turn, micGranted, micEnabled])

  const state = frame?.state

  return (
    <div ref={containerRef}
         className="flex h-screen w-screen overflow-hidden relative bg-slate-950 text-slate-100"
         style={{
           backgroundImage: 'radial-gradient(circle at 12% 12%, rgba(56,189,248,0.18), transparent 22%), radial-gradient(circle at 92% 18%, rgba(168,85,247,0.14), transparent 20%), linear-gradient(180deg, #020617 0%, #070b16 55%, #111827 100%)'
         }}>

      {/* ── left: video feed ──────────────────────────────────────────── */}
      <main className="flex-1 relative flex items-center justify-center px-6 py-8 overflow-hidden">
        <div className="absolute inset-0 pointer-events-none bg-[radial-gradient(circle_at_top_left,rgba(255,255,255,0.12),transparent_24%),radial-gradient(circle_at_bottom_right,rgba(79,70,229,0.12),transparent_22%)]" />

        <div className="relative w-full h-full max-h-[calc(100vh-3rem)] max-w-[70rem] rounded-[32px] border border-white/10 bg-slate-950/80 shadow-[0_40px_120px_-64px_rgba(56,189,248,0.25)] backdrop-blur-2xl overflow-hidden">
          {phase === 'error' ? (
            <div className="flex h-full flex-col items-center justify-center gap-6 p-8 text-center text-slate-200">
              <div className="w-16 h-16 rounded-full bg-red-500/10 flex items-center justify-center">
                <svg className="w-8 h-8 text-red-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                        d="M12 9v2m0 4h.01M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z"/>
                </svg>
              </div>
              <div>
                <p className="text-red-300 font-semibold text-2xl">Connection problem</p>
                <p className="text-slate-400 text-sm max-w-lg mx-auto">
                  {(state?.message ?? '').toLowerCase().includes('camera')
                    ? 'Docker ichida USB kameraga kirish mumkin emas.'
                    : 'Backend bilan bog‘lanishda xato yuz berdi.'}
                </p>
              </div>
              <div className="bg-slate-900/95 rounded-3xl p-5 text-left text-sm space-y-3 w-full max-w-md ring-1 ring-white/5">
                <p className="text-cyan-300 font-semibold">Yechim:</p>
                <p className="text-slate-300">
                  <span className="font-mono bg-slate-800 px-2 py-0.5 rounded">start_web.bat</span>
                  {' '}faylini ishga tushiring — backend nativ, kamera ishlaydi.
                </p>
                <p className="text-slate-500 text-xs">
                  Yoki: <code className="text-slate-400">cd backend &amp;&amp; python main.py</code>
                </p>
              </div>
              <button onClick={() => window.location.reload()}
                      className="px-6 py-2.5 bg-cyan-500/95 hover:bg-cyan-400 rounded-2xl text-sm text-slate-950 font-semibold transition-colors">
                Retry
              </button>
            </div>
          ) : frame?.image ? (
            <div className="relative h-full w-full overflow-hidden bg-slate-950">
              <div className="absolute inset-0 bg-gradient-to-b from-white/5 via-transparent to-slate-950/80" />
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={`data:image/jpeg;base64,${frame.image}`}
                alt="chess board"
                className="relative h-full w-full object-contain"
                style={{ imageRendering: 'auto' }}
              />
            </div>
          ) : (
            <div className="flex flex-col items-center gap-3 text-slate-300">
              <div className="flex h-16 w-16 items-center justify-center rounded-[24px] bg-slate-900/80 ring-1 ring-white/10 shadow-xl">
                <svg className="w-10 h-10 animate-spin text-cyan-300" fill="none" viewBox="0 0 24 24">
                  <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"/>
                  <path className="opacity-75" fill="currentColor"
                        d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"/>
                </svg>
              </div>
              <span className="text-sm text-slate-300">
                {connected ? 'Loading camera...' : 'Connecting to backend...'}
              </span>
            </div>
          )}

          {/* camera selection overlay */}
          {!cameraConfirmed && (
            <div className="absolute inset-0 z-50 flex items-center justify-center bg-slate-950/90 backdrop-blur-sm">
              <div className="bg-slate-900 rounded-[32px] p-8 max-w-md text-center space-y-6 shadow-2xl ring-1 ring-white/10">
                <div className="text-left">
                  <h3 className="text-2xl font-semibold text-white">Choose camera</h3>
                  <p className="text-slate-400 text-sm mt-2">
                    Select the USB camera you want to use. The backend will connect to the chosen camera index.
                  </p>
                </div>

                {cameraLoadError ? (
                  <div className="space-y-3 text-left text-slate-300">
                    <p>Unable to load camera list from backend.</p>
                    <p className="text-slate-500 text-sm">Make sure the backend is running on port 8001 and reload the page.</p>
                  </div>
                ) : cameras.length > 0 ? (
                  <div className="grid gap-3">
                    {cameras.map((camera) => (
                      <button
                        key={camera.index}
                        onClick={() => {
                          setCameraIndex(camera.index)
                          setCameraConfirmed(true)
                        }}
                        className="w-full rounded-2xl border border-white/10 bg-slate-800 px-4 py-3 text-left text-sm text-slate-100 hover:bg-slate-700 transition"
                      >
                        <div className="flex items-center justify-between gap-3">
                          <span className="font-medium">{camera.label}</span>
                          <span className="text-slate-400 text-xs">#{camera.index}</span>
                        </div>
                        <p className="text-slate-500 text-xs mt-1">Select this camera device.</p>
                      </button>
                    ))}
                  </div>
                ) : (
                  <div className="text-slate-300">
                    <p>Searching for cameras...</p>
                    <p className="text-slate-500 text-sm">If you have multiple cameras, they will appear here shortly.</p>
                  </div>
                )}

                <button
                  onClick={() => {
                    setCameraIndex(cameras[0]?.index ?? 0)
                    setCameraConfirmed(true)
                  }}
                  className="w-full rounded-2xl bg-cyan-500 px-4 py-3 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400"
                >
                  Use default camera
                </button>
              </div>
            </div>
          )}

          {/* side selector overlay */}
          {!sideChosen && cameraConfirmed && <SideSelector onSelect={handleSelectSide} />}

          {/* microphone permission overlay */}
          {sideChosen && !micGranted && (
            <div className="absolute inset-0 z-50 flex items-center justify-center bg-slate-950/80 backdrop-blur-sm">
              <div className="bg-slate-900 rounded-[32px] p-8 max-w-sm text-center space-y-6 shadow-2xl ring-1 ring-white/10">
                <div className="w-16 h-16 rounded-full bg-cyan-500/10 flex items-center justify-center mx-auto">
                  <svg className="w-8 h-8 text-cyan-300" fill="currentColor" viewBox="0 0 20 20">
                    <path d="M10 1a4 4 0 00-4 4v5a4 4 0 108 0V5a4 4 0 00-4-4zM3 8.5a1 1 0 11-2 0 1 1 0 012 0zm14 0a1 1 0 11-2 0 1 1 0 012 0z" />
                  </svg>
                </div>
                <div>
                  <h3 className="text-xl font-semibold text-white mb-2">Enable Voice Commands</h3>
                  <p className="text-slate-400 text-sm">
                    Click below to allow microphone access. You can then control the game with voice.
                  </p>
                </div>
                <button
                  onClick={requestMicrophoneAccess}
                  className="w-full px-6 py-3 bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold rounded-2xl transition-colors flex items-center justify-center gap-2"
                >
                  <svg className="w-5 h-5" fill="currentColor" viewBox="0 0 20 20">
                    <path d="M10 1a4 4 0 00-4 4v5a4 4 0 108 0V5a4 4 0 00-4-4z" />
                  </svg>
                  Enable Microphone
                </button>
                <p className="text-slate-500 text-xs">You can use keyboard shortcuts without this (H for hint, etc)</p>
              </div>
            </div>
          )}

          {/* position confirm overlay */}
          {sideChosen && phase === 'confirming' && state && (
            <PositionConfirm
              state={state}
              onConfirm={(turn) => send({ type: 'confirm_position', turn })}
              onFresh={() => send({ type: 'fresh_start' })}
            />
          )}

          {/* loading progress bar (bottom of video) */}
          {sideChosen && phase === 'loading' && (
            <div className="absolute bottom-0 left-0 right-0">
              <div className="h-1 bg-slate-900">
                <div className="h-full bg-cyan-400 transition-all duration-300"
                     style={{ width: `${(state?.loading_progress ?? 0) * 100}%` }} />
              </div>
              <div className="bg-slate-950/80 text-center py-2 text-xs text-slate-400 backdrop-blur-sm">
                Scanning board... {state?.detected_pieces ?? 0} pieces
              </div>
            </div>
          )}

          {/* connection badge */}
          {!connected && sideChosen && (
            <div className="absolute top-3 left-3 rounded-full bg-red-500/90 px-3 py-1.5 text-xs font-medium text-white flex items-center gap-2">
              <span className="h-2 w-2 rounded-full bg-white animate-pulse" />
              Reconnecting...
            </div>
          )}

          {/* mic status indicator */}
          {sideChosen && micGranted && (
            <div className="absolute bottom-3 left-3 rounded-full bg-slate-900/90 px-3 py-2 text-xs font-medium text-slate-100 flex items-center gap-2">
              <span className={`h-2 w-2 rounded-full ${micEnabled ? (micActive ? 'bg-red-500 animate-pulse' : 'bg-cyan-400') : 'bg-gray-500'}`} />
              <span>{micEnabled ? (micActive ? 'Listening...' : 'Voice ready') : 'Voice disabled'}</span>
              <button
                onClick={() => setMicEnabled((enabled) => !enabled)}
                className="rounded-full bg-white/10 px-2.5 py-1 text-[11px] font-semibold uppercase tracking-[0.12em] text-slate-100 hover:bg-white/15 transition"
              >
                {micEnabled ? 'Turn off' : 'Turn on'}
              </button>
              {micEnabled && lastTtsText && (
                <span className="max-w-xs truncate text-slate-400">"{lastTtsText}"</span>
              )}
            </div>
          )}
        </div>
      </main>

      {/* ── right: HUD ───────────────────────────────────────────────── */}
      {sideChosen && state && (
        <HUD
          state={state}
          connected={connected}
          onHint={()        => send({ type: 'hint' })}
          onReset={()       => send({ type: 'reset' })}
          onClearHint={()   => send({ type: 'clear_hint' })}
          onRecalibrate={() => send({ type: 'recalibrate' })}
        />
      )}
    </div>
  )
}
