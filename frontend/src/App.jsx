import React, { useState } from 'react'
import UrlInput from './components/UrlInput.jsx'
import PostPreview from './components/PostPreview.jsx'
import ExplanationPanel from './components/ExplanationPanel.jsx'
import DebugPanel from './components/DebugPanel.jsx'
import { explainPost } from './api.js'

export default function App() {
  const [uiState, setUiState] = useState('empty')
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [useCache, setUseCache] = useState(true)
  const [debugMode, setDebugMode] = useState(true)

  async function handleSubmit(url) {
    setUiState('loading')
    setError(null)
    setResult(null)
    try {
      const data = await explainPost(url, { useCache, debug: debugMode })
      setResult(data)
      setUiState('results')
    } catch (err) {
      setError(err.message)
      setUiState('empty')
    }
  }

  return (
    <div className="min-h-screen bg-slate-50">
      {/* Header */}
      <header className="bg-white border-b border-orange-100 shadow-sm">
        <div className="max-w-3xl mx-auto px-4 py-4 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <RapidCanvasLogo />
            <div>
              <h1 className="text-xl font-bold text-slate-900 leading-tight">
                Post Explainer
              </h1>
              <p className="text-sm text-slate-500">
                AI-powered context for Bluesky, Reddit &amp; Twitter/X
              </p>
            </div>
          </div>

          {/* Toggles */}
          <div className="flex items-center gap-3">
            <Toggle
              label="Cache"
              active={useCache}
              onChange={setUseCache}
              activeColor="bg-gradient-to-r from-pink-500 to-orange-400"
              hint={useCache ? 'Using cached results' : 'Fresh calls only'}
            />
            <Toggle
              label="Debug"
              active={debugMode}
              onChange={setDebugMode}
              activeColor="bg-gradient-to-r from-pink-500 to-orange-400"
              hint={debugMode ? 'Pipeline trace ON' : 'Pipeline trace OFF'}
            />
          </div>
        </div>
      </header>

      <main className="max-w-3xl mx-auto px-4 py-8 space-y-6">
        <UrlInput
          onSubmit={handleSubmit}
          isLoading={uiState === 'loading'}
        />

        {error && (
          <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
            <strong>Error:</strong> {error}
          </div>
        )}

        {uiState === 'loading' && (
          <div className="space-y-4 animate-pulse">
            <div className="h-32 rounded-xl bg-slate-200" />
            <div className="space-y-3">
              {[1, 2, 3].map(i => (
                <div key={i} className="h-16 rounded-lg bg-slate-200" />
              ))}
            </div>
          </div>
        )}

        {uiState === 'results' && result && (
          <>
            <PostPreview post={result.post} />
            <ExplanationPanel
              explanation={result.explanation}
              citationIds={result.citation_ids}
              sources={result.sources}
              mediaNote={result.post.media_note}
              cost={result.cost}
            />
            <DebugPanel
              queriesUsed={result.queries_used}
              timingMs={result.timing_ms}
              cacheHits={result.cache_hits}
              debugInfo={result.debug_info}
            />
          </>
        )}
      </main>

      <footer className="max-w-3xl mx-auto px-4 py-6 text-center text-xs text-slate-400">
        Powered by OpenAI + Tavily &mdash; explanations are AI-generated and may not be perfect
      </footer>
    </div>
  )
}

/* ── RapidCanvas logo ────────────────────────────────────────────────────── */
function RapidCanvasLogo() {
  return (
    <img src="/logo.png" alt="RapidCanvas" className="w-9 h-9 object-contain" />
  )
}

/* ── Toggle pill component ───────────────────────────────────────────────── */
function Toggle({ label, active, onChange, activeColor, hint }) {
  return (
    <button
      type="button"
      onClick={() => onChange(v => !v)}
      title={hint}
      className={`
        flex items-center gap-2 px-3 py-1.5 rounded-full border text-xs font-semibold
        transition-all select-none
        ${active
          ? `${activeColor} text-white border-transparent shadow-sm`
          : 'bg-white text-slate-500 border-slate-200 hover:border-slate-300'}
      `}
    >
      <span
        className={`w-2 h-2 rounded-full transition-colors ${active ? 'bg-white/70' : 'bg-slate-300'}`}
      />
      {label}
    </button>
  )
}
