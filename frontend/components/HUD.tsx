'use client'

import { GameState, HintData } from '@/lib/useChessSocket'

interface Props {
  state: GameState
  connected: boolean
  onHint: () => void
  onReset: () => void
  onClearHint: () => void
  onRecalibrate: () => void
}

function ConfidenceBar({ value }: { value: number }) {
  const color = value >= 70 ? 'bg-success' : value >= 45 ? 'bg-warning' : 'bg-danger'
  return (
    <div className="w-full h-2 bg-gray-700 rounded-full overflow-hidden">
      <div className={`h-full rounded-full transition-all duration-500 ${color}`}
           style={{ width: `${value}%` }} />
    </div>
  )
}

function MoveList({ history }: { history: string[] }) {
  const pairs: string[] = []
  for (let i = 0; i < history.length; i += 2) {
    const n = Math.floor(i / 2) + 1
    pairs.push(`${n}. ${history[i]}${history[i + 1] ? '  ' + history[i + 1] : ''}`)
  }
  const visible = pairs.slice(-8)
  return (
    <div className="move-list space-y-0.5">
      {visible.map((line, i) => (
        <p key={i}
           className={`text-xs font-mono px-1 py-0.5 rounded ${
             i === visible.length - 1
               ? 'text-success font-semibold bg-success/10'
               : 'text-gray-400'
           }`}>
          {line}
        </p>
      ))}
    </div>
  )
}

export default function HUD({ state, connected, onHint, onReset, onClearHint, onRecalibrate }: Props) {
  const isWhite    = state.player_side === 'white'
  const isTurn     = state.is_player_turn
  const phase      = state.phase
  const isPlaying  = phase === 'playing' || phase === 'game_over'

  return (
    <aside className="w-80 shrink-0 bg-card border-l border-border flex flex-col overflow-hidden">
      {/* header */}
      <div className="px-4 py-3 border-b border-border flex items-center justify-between">
        <h2 className="text-accent font-bold tracking-wide text-sm">Chess Vision AI</h2>
        <span className={`w-2 h-2 rounded-full ${connected ? 'bg-success' : 'bg-danger'}`} />
      </div>

      <div className="flex-1 overflow-y-auto p-4 space-y-4">

        {/* side + turn */}
        {isPlaying && (
          <div className="bg-gray-800 rounded-xl p-3 space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-gray-400 text-xs">Your side</span>
              <span className={`font-semibold text-sm ${isWhite ? 'text-white' : 'text-gray-300'}`}>
                {isWhite ? '♔ White' : '♚ Black'}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-gray-400 text-xs">Status</span>
              {state.game_over_text ? (
                <span className="text-warning font-bold text-xs">{state.game_over_text}</span>
              ) : state.hand_on_board ? (
                <span className="text-danger text-xs font-semibold animate-pulse">HAND DETECTED</span>
              ) : isTurn ? (
                <span className="text-success font-bold text-xs flex items-center gap-1">
                  <span className="w-1.5 h-1.5 rounded-full bg-success inline-block animate-pulse" />
                  YOUR TURN
                </span>
              ) : (
                <span className="text-gray-400 text-xs">
                  {state.turn === 'white' ? "White's turn" : "Black's turn"}
                </span>
              )}
            </div>
            {state.check && (
              <div className="text-warning text-xs font-bold text-center bg-warning/10 rounded py-1">
                CHECK!
              </div>
            )}
            <div className="flex items-center justify-between">
              <span className="text-gray-400 text-xs">Move</span>
              <span className="text-gray-300 text-xs">{state.move_count}</span>
            </div>
          </div>
        )}

        {/* FEN */}
        {isPlaying && (
          <div className="bg-gray-800 rounded-xl p-3">
            <p className="text-gray-500 text-xs mb-1">Position (FEN)</p>
            <p className="text-gray-400 text-xs font-mono break-all leading-relaxed">
              {state.fen.split(' ')[0]}
            </p>
          </div>
        )}

        {/* hint */}
        {isPlaying && (
          <div className="bg-gray-800 rounded-xl p-3 space-y-3">
            <p className="text-accent font-semibold text-sm">Best Move</p>

            {state.hint ? (
              <>
                <p className="text-success font-bold text-3xl tracking-wide">
                  {state.hint.san}
                </p>
                <p className="text-gray-300 text-xs leading-relaxed">
                  {state.hint.text}
                </p>
                <div className="space-y-1">
                  <div className="flex justify-between items-center">
                    <span className="text-gray-500 text-xs">{state.hint.eval}</span>
                    <span className={`text-xs font-semibold ${
                      state.hint.confidence >= 70 ? 'text-success' :
                      state.hint.confidence >= 45 ? 'text-warning' : 'text-danger'
                    }`}>
                      {state.hint.confidence.toFixed(0)}%
                    </span>
                  </div>
                  <ConfidenceBar value={state.hint.confidence} />
                </div>
                <button onClick={onClearHint}
                        className="text-xs text-gray-500 hover:text-gray-300 transition-colors">
                  Clear hint (ESC)
                </button>
              </>
            ) : (
              <p className="text-gray-500 text-xs">
                {!isTurn ? "Wait for your turn..." : "Press H to get a hint"}
              </p>
            )}
          </div>
        )}

        {/* move history */}
        {isPlaying && state.san_history.length > 0 && (
          <div className="bg-gray-800 rounded-xl p-3">
            <p className="text-gray-500 text-xs mb-2">Moves</p>
            <MoveList history={state.san_history} />
          </div>
        )}

        {/* loading */}
        {phase === 'loading' && (
          <div className="bg-gray-800 rounded-xl p-4 space-y-3">
            <p className="text-accent font-semibold text-sm">Initialising...</p>
            <div className="w-full h-2 bg-gray-700 rounded-full overflow-hidden">
              <div className="h-full bg-accent rounded-full transition-all duration-300"
                   style={{ width: `${(state.loading_progress ?? 0) * 100}%` }} />
            </div>
            <p className="text-gray-400 text-xs">
              Scanning board — {state.detected_pieces} pieces found
            </p>
          </div>
        )}

        {/* error */}
        {phase === 'error' && (
          <div className="space-y-3">
            <div className="bg-danger/10 border border-danger/30 rounded-xl p-4">
              <p className="text-danger font-bold text-sm mb-2">
                {state.message ?? 'Unknown error'}
              </p>
              {(state.message ?? '').toLowerCase().includes('camera') && (
                <div className="space-y-2 text-xs text-gray-300 leading-relaxed">
                  <p className="font-semibold text-warning">Yechim:</p>
                  <p>Docker ichida kamera ko'rinmaydi. Quyidagilardan birini bajaring:</p>
                  <ol className="list-decimal list-inside space-y-1 text-gray-400">
                    <li>
                      <span className="text-gray-200 font-medium">start_web.bat</span>
                      {' '}ni ishga tushiring — backend nativ, frontend Docker'da ishlaydi.
                    </li>
                    <li>
                      Linux'da:
                      <code className="block bg-gray-900 rounded px-2 py-1 mt-1 font-mono text-gray-300">
                        docker compose -f docker-compose.yml{'\n'}  -f docker-compose.camera.yml up -d
                      </code>
                    </li>
                    <li>
                      Yoki backend'ni to'g'ridan-to'g'ri ishga tushiring:
                      <code className="block bg-gray-900 rounded px-2 py-1 mt-1 font-mono text-gray-300">
                        cd backend{'\n'}python main.py
                      </code>
                    </li>
                  </ol>
                </div>
              )}
            </div>
            <button
              onClick={() => window.location.reload()}
              className="w-full py-2 bg-gray-700 hover:bg-gray-600 text-gray-200
                         text-sm rounded-xl transition-colors"
            >
              Retry connection
            </button>
          </div>
        )}
      </div>

      {/* controls */}
      {isPlaying && (
        <div className="border-t border-border p-4 space-y-3">
          <div className="grid grid-cols-2 gap-2">
            <button onClick={onHint} disabled={!isTurn || !!state.game_over_text}
                    className="py-2.5 bg-accent text-gray-900 font-bold rounded-xl
                               hover:bg-cyan-400 active:scale-95 transition-all text-sm
                               disabled:opacity-40 disabled:cursor-not-allowed">
              H — Hint
            </button>
            <button onClick={onReset}
                    className="py-2.5 bg-gray-700 text-gray-200 font-medium rounded-xl
                               hover:bg-gray-600 active:scale-95 transition-all text-sm border border-border">
              R — Reset
            </button>
            <button onClick={onRecalibrate}
                    className="py-2.5 bg-gray-700 text-gray-200 font-medium rounded-xl
                               hover:bg-gray-600 active:scale-95 transition-all text-sm border border-border">
              C — Corners
            </button>
            <button onClick={onClearHint}
                    className="py-2.5 bg-gray-700 text-gray-200 font-medium rounded-xl
                               hover:bg-gray-600 active:scale-95 transition-all text-sm border border-border">
              ESC — Clear
            </button>
          </div>
        </div>
      )}
    </aside>
  )
}
