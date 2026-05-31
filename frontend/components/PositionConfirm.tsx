'use client'

import { useState } from 'react'
import { GameState } from '@/lib/useChessSocket'

interface Props {
  state: GameState
  onConfirm: (turn: 'white' | 'black') => void
  onFresh:   () => void
}

export default function PositionConfirm({ state, onConfirm, onFresh }: Props) {
  const [turn, setTurn] = useState<'white' | 'black'>('white')
  const isStart = state.position_label === 'Starting position'

  return (
    <div className="absolute inset-0 z-40 flex items-end justify-center pb-4 pointer-events-none">
      <div className="pointer-events-auto bg-gray-900/95 backdrop-blur border border-border
                      rounded-2xl p-5 w-full max-w-xl mx-4 shadow-2xl">
        <div className="flex items-center gap-2 mb-3">
          <span className={`w-2 h-2 rounded-full ${isStart ? 'bg-success' : 'bg-accent'}`} />
          <span className={`font-semibold text-sm ${isStart ? 'text-success' : 'text-accent'}`}>
            {state.position_label}
          </span>
          <span className="ml-auto text-gray-500 text-xs">
            {state.detected_pieces} pieces detected
          </span>
        </div>

        <p className="text-gray-400 text-xs font-mono mb-4 truncate">
          {state.fen.split(' ')[0]}
        </p>

        <div className="flex items-center gap-3 mb-4">
          <span className="text-gray-400 text-sm">Turn to move:</span>
          <div className="flex gap-2">
            {(['white', 'black'] as const).map(s => (
              <button
                key={s}
                onClick={() => setTurn(s)}
                className={`px-4 py-1.5 rounded-lg text-sm font-medium transition-all ${
                  turn === s
                    ? s === 'white'
                      ? 'bg-white text-gray-900'
                      : 'bg-gray-700 text-white border border-gray-500'
                    : 'bg-gray-800 text-gray-400 hover:bg-gray-700'
                }`}
              >
                {s === 'white' ? '♔ White' : '♚ Black'}
              </button>
            ))}
          </div>
        </div>

        <div className="flex gap-3">
          <button
            onClick={() => onConfirm(turn)}
            className="flex-1 py-2.5 bg-accent text-gray-900 font-bold rounded-xl
                       hover:bg-cyan-400 active:scale-95 transition-all text-sm"
          >
            Confirm &amp; Start
          </button>
          <button
            onClick={onFresh}
            className="px-5 py-2.5 bg-gray-800 text-gray-300 font-medium rounded-xl
                       border border-border hover:bg-gray-700 active:scale-95 transition-all text-sm"
          >
            Fresh Start
          </button>
        </div>

        <p className="text-gray-600 text-xs text-center mt-3">
          <kbd className="bg-gray-800 px-1.5 py-0.5 rounded">W</kbd> White &nbsp;
          <kbd className="bg-gray-800 px-1.5 py-0.5 rounded">B</kbd> Black &nbsp;
          <kbd className="bg-gray-800 px-1.5 py-0.5 rounded">Space</kbd> Confirm &nbsp;
          <kbd className="bg-gray-800 px-1.5 py-0.5 rounded">R</kbd> Fresh start
        </p>
      </div>
    </div>
  )
}
