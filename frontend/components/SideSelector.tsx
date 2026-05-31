'use client'

interface Props {
  onSelect: (side: 'white' | 'black') => void
}

export default function SideSelector({ onSelect }: Props) {
  return (
    <div className="absolute inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-sm">
      <div className="bg-card rounded-2xl p-10 flex flex-col items-center gap-8 shadow-2xl border border-border max-w-sm w-full mx-4">
        <div>
          <h1 className="text-2xl font-bold text-accent text-center tracking-wide">
            Chess Vision AI
          </h1>
          <p className="text-gray-400 text-sm text-center mt-1">Real-time coaching assistant</p>
        </div>

        <p className="text-gray-300 font-medium">Select your side:</p>

        <div className="flex gap-4 w-full">
          <button
            onClick={() => onSelect('white')}
            className="flex-1 py-5 rounded-xl bg-white text-gray-900 font-bold text-lg
                       hover:bg-gray-100 active:scale-95 transition-all shadow-lg
                       flex flex-col items-center gap-2"
          >
            <span className="text-3xl">♔</span>
            <span>White</span>
          </button>

          <button
            onClick={() => onSelect('black')}
            className="flex-1 py-5 rounded-xl bg-gray-800 text-white font-bold text-lg
                       border border-gray-600 hover:bg-gray-700 active:scale-95 transition-all
                       shadow-lg flex flex-col items-center gap-2"
          >
            <span className="text-3xl">♚</span>
            <span>Black</span>
          </button>
        </div>

        <p className="text-gray-500 text-xs text-center">
          Press <kbd className="bg-gray-700 px-1.5 py-0.5 rounded text-gray-300">H</kbd> anytime for Stockfish hint
        </p>
      </div>
    </div>
  )
}
