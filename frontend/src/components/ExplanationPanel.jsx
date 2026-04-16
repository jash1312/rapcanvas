import React from 'react'
import CitationPopover from './CitationPopover.jsx'

/**
 * Render text, replacing [N] markers with CitationPopover components.
 */
function InlineCitations({ text, sources }) {
  const parts = text.split(/(\[\d+(?:,\s*\d+)*\])/)
  return (
    <>
      {parts.map((part, idx) => {
        const match = part.match(/^\[(\d+(?:,\s*\d+)*)\]$/)
        if (match) {
          const ids = match[1].split(',').map(s => parseInt(s.trim(), 10))
          return (
            <span key={idx}>
              {ids.map(id => (
                <CitationPopover key={id} id={id} source={sources[id - 1] || null} />
              ))}
            </span>
          )
        }
        return <span key={idx}>{part}</span>
      })}
    </>
  )
}

/**
 * ExplanationPanel — shows the LLM explanation paragraph and cited sources.
 */
export default function ExplanationPanel({ explanation, citationIds, sources, mediaNote, cost }) {
  if (!explanation) {
    return (
      <div className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-700">
        No explanation was generated. The post may lack enough context in search results.
      </div>
    )
  }

  const citedIds = citationIds && citationIds.length > 0
    ? citationIds
    : [...new Set((explanation.match(/\[(\d+)\]/g) || []).map(m => parseInt(m.slice(1, -1), 10)))]
          .sort((a, b) => a - b)

  return (
    <div className="space-y-4">

      {/* ── Media unavailability notice (e.g. Twitter/X) ── */}
      {mediaNote && (
        <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-700">
          <span className="shrink-0">⚠️</span>
          <span>{mediaNote}</span>
        </div>
      )}

      {/* ── Explanation paragraph ── */}
      <div className="rounded-xl border border-orange-200 bg-orange-50 px-5 py-4">
        <p className="text-xs font-semibold uppercase tracking-wide text-orange-500 mb-2">
          Explanation
        </p>
        <p className="text-sm text-slate-800 leading-relaxed">
          <InlineCitations text={explanation} sources={sources} />
        </p>
      </div>

      {/* ── Sources ── */}
      {citedIds.length > 0 && (
        <div className="space-y-1.5">
          <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Sources
          </p>
          <div className="space-y-1">
            {citedIds.map(id => {
              const src = sources[id - 1]
              if (!src) return null
              return (
                <div key={id} className="flex items-start gap-2 text-xs text-slate-600">
                  <span className="shrink-0 font-mono font-bold text-slate-400 w-5 text-right">
                    [{id}]
                  </span>
                  <a
                    href={src.source_url}
                    target="_blank"
                    rel="noreferrer"
                    className="hover:underline text-orange-600 font-medium"
                  >
                    {src.source_title}
                  </a>
                  <span className="text-slate-400 truncate max-w-xs hidden sm:block">
                    — {src.fact.slice(0, 80)}{src.fact.length > 80 ? '…' : ''}
                  </span>
                </div>
              )
            })}
          </div>
        </div>
      )}

      {/* ── Cost strip ── */}
      {cost && (
        <div className="flex items-center gap-3 flex-wrap rounded-lg border border-slate-100 bg-slate-50 px-4 py-2 text-xs text-slate-500 select-none">
          <span className="font-semibold text-slate-700">
            Query cost:&nbsp;
            <span className="text-orange-500 font-bold">${cost.total_usd.toFixed(4)}</span>
          </span>
          <span className="text-slate-300">|</span>
          <span>LLM <span className="font-medium text-slate-600">${cost.llm_cost_usd.toFixed(4)}</span></span>
          <span className="text-slate-300">|</span>
          <span>Search <span className="font-medium text-slate-600">${cost.tavily_cost_usd.toFixed(4)}</span></span>
          <span className="text-slate-300">|</span>
          <span>{(cost.input_tokens + cost.output_tokens).toLocaleString()} tokens</span>
          {cost.tavily_calls > 0 && (
            <>
              <span className="text-slate-300">|</span>
              <span>{cost.tavily_calls} search call{cost.tavily_calls !== 1 ? 's' : ''}</span>
            </>
          )}
        </div>
      )}

    </div>
  )
}
