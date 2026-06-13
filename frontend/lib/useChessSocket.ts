'use client'

import { useCallback, useEffect, useRef, useState } from 'react'

export interface HintData {
  san: string
  text: string
  eval: string
  confidence: number
}

export interface GameState {
  phase: 'loading' | 'confirming' | 'playing' | 'game_over' | 'error'
  player_side: 'white' | 'black'
  fen: string
  turn: 'white' | 'black'
  is_player_turn: boolean
  move_count: number
  san_history: string[]
  hint: HintData | null
  hint_speak: boolean
  hand_on_board: boolean
  game_over_text: string | null
  position_label: string
  loading_progress: number
  detected_pieces: number
  check: boolean
  message?: string
}

export interface FrameData {
  image: string
  state: GameState
}

const DEFAULT_WS_URL = 'ws://localhost:8001/ws'

export function useChessSocket(wsUrl: string | null = null) {
  const [frame, setFrame]       = useState<FrameData | null>(null)
  const [connected, setConnected] = useState(false)
  const [micActive, setMicActive] = useState(false)
  const [micEnabled, setMicEnabled] = useState(false)
  const [lastTtsText, setLastTtsText] = useState<string>('')
  const [micGranted, setMicGranted] = useState(false)
  const wsRef     = useRef<WebSocket | null>(null)
  const lastHint  = useRef<string>('')
  const lastHintTime = useRef<number>(0)
  const retryRef  = useRef<ReturnType<typeof setTimeout>>()
  const speakTimeout = useRef<number | null>(null)

  const send = useCallback((msg: object) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(msg))
    }
  }, [])

  const speakHint = useCallback((text: string) => {
    if (typeof window === 'undefined') return
    const synth = window.speechSynthesis
    if (!synth) return

    const now = Date.now()
    if (text === lastHint.current && now - lastHintTime.current < 1200) {
      console.log('[TTS] skip duplicate hint:', text)
      return
    }

    lastHint.current = text
    lastHintTime.current = now
    console.log('[TTS] playing hint:', text)
    setLastTtsText(text)

    const play = () => {
      const utt = new SpeechSynthesisUtterance(text)
      utt.lang  = 'en-US'
      utt.rate  = 1.05
      utt.pitch = 1.0

      const voices = synth.getVoices()
      const en = voices.find(v => v.lang.startsWith('en-US')) ||
                 voices.find(v => v.lang.startsWith('en'))
      if (en) utt.voice = en

      utt.onerror = (event) => {
        if (event.error !== 'interrupted') {
          console.warn('[TTS] speak failed:', event)
        }
      }
      synth.speak(utt)
    }

    if (speakTimeout.current) {
      window.clearTimeout(speakTimeout.current)
      speakTimeout.current = null
    }

    if (synth.speaking || synth.pending) {
      synth.cancel()
      speakTimeout.current = window.setTimeout(() => {
        play()
        speakTimeout.current = null
      }, 180)
    } else {
      play()
    }
  }, [])

  useEffect(() => {
    if (!wsUrl) {
      setConnected(false)
      setFrame(null)
      return
    }

    function connect() {
      if (!wsUrl) return
      const ws = new WebSocket(wsUrl)
      wsRef.current = ws

      ws.onopen  = () => { setConnected(true) }

      ws.onclose = () => {
        setConnected(false)
        retryRef.current = setTimeout(connect, 2500)
      }

      ws.onerror = () => ws.close()

      ws.onmessage = (e) => {
        const data = JSON.parse(e.data as string)
        if (data.type !== 'frame') return

        const fd: FrameData = { image: data.image, state: data.state }
        setFrame(fd)

        // Browser TTS via Web Speech API
        if (data.state?.hint_speak && data.state?.hint?.text) {
          speakHint(data.state.hint.text as string)
        }
      }
    }

    connect()
    return () => {
      clearTimeout(retryRef.current)
      wsRef.current?.close()
    }
  }, [wsUrl, speakHint])

  // Expose start/stop controls so callers (voice commands) can manage connection
  const start = useCallback(() => {
    if (!wsUrl) return
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) return
    // reuse the logic in useEffect: create a new connection
    const ws = new WebSocket(wsUrl)
    wsRef.current = ws

    ws.onopen  = () => { setConnected(true) }
    ws.onclose = () => {
      setConnected(false)
      retryRef.current = setTimeout(start, 2500)
    }
    ws.onerror = () => ws.close()
    ws.onmessage = (e) => {
      const data = JSON.parse(e.data as string)
      if (data.type !== 'frame') return

      const fd: FrameData = { image: data.image, state: data.state }
      setFrame(fd)

      if (data.state?.hint_speak && data.state?.hint?.text) {
        speakHint(data.state.hint.text as string)
      }
    }
  }, [wsUrl, speakHint])

  const stop = useCallback(() => {
    clearTimeout(retryRef.current)
    try { wsRef.current?.close() } catch (e) {}
    wsRef.current = null
    setConnected(false)
  }, [])

  const requestMicrophoneAccess = useCallback(async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      // Stop the stream immediately; we just needed permission
      stream.getTracks().forEach(track => track.stop())
      setMicGranted(true)
      setMicEnabled(true)
      console.log('[MIC] Permission granted!')
    } catch (err) {
      console.error('[MIC] Permission denied:', err)
      alert('Microphone permission is required for voice commands.')
    }
  }, [])

  return { frame, connected, send, start, stop, micActive, setMicActive, lastTtsText, micGranted, micEnabled, setMicEnabled, requestMicrophoneAccess }
}
