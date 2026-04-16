import React, { useState } from 'react'

/**
 * DebugPanel — shows pipeline timing (always) plus a full pipeline trace
 * when debug_info is present (i.e. the request was made with debug: true).
 */
export default function DebugPanel({ queriesUsed, timingMs, cacheHits, debugInfo }) {
  const [open, setOpen] = useState(false)

  const totalMs = timingMs
    ? Object.values(timingMs).reduce((a, b) => a + b, 0)
    : 0

  const stages = timingMs
    ? Object.entries(timingMs).sort((a, b) => b[1] - a[1])
    : []

  return (
    <div className="rounded-xl border border-slate-200 bg-white shadow-sm overflow-hidden">
      {/* Toggle header */}
      <button
        type="button"
        onClick={() => setOpen(v => !v)}
        className="w-full flex items-center justify-between px-4 py-3 text-sm font-medium text-slate-600 hover:bg-slate-50 transition-colors"
        aria-expanded={open}
      >
        <span className="flex items-center gap-2">
          <span>🔍</span>
          <span>Debug Info</span>
          {cacheHits > 0 && (
            <span className="text-xs font-normal bg-orange-100 text-orange-700 rounded-full px-2 py-0.5">
              {cacheHits} cache hit{cacheHits !== 1 ? 's' : ''}
            </span>
          )}
          {debugInfo && (
            <span className="text-xs font-normal bg-violet-100 text-violet-700 rounded-full px-2 py-0.5">
              full trace
            </span>
          )}
        </span>
        <svg
          className={`w-4 h-4 transition-transform ${open ? 'rotate-180' : ''}`}
          viewBox="0 0 20 20" fill="currentColor"
        >
          <path fillRule="evenodd"
            d="M5.293 7.293a1 1 0 011.414 0L10 10.586l3.293-3.293a1 1 0
               111.414 1.414l-4 4a1 1 0 01-1.414 0l-4-4a1 1 0 010-1.414z"
            clipRule="evenodd"
          />
        </svg>
      </button>

      {open && (
        <div className="border-t border-slate-100 px-4 py-4 space-y-6 text-sm">

          {/* ── Timing ── */}
          {stages.length > 0 && (
            <Section title={`Pipeline Timing — ${totalMs.toLocaleString()} ms total`}>
              <div className="space-y-1.5">
                {stages.map(([stage, ms]) => {
                  const pct = totalMs > 0 ? Math.round((ms / totalMs) * 100) : 0
                  return (
                    <div key={stage} className="flex items-center gap-2">
                      <span className="w-20 text-xs text-slate-500 capitalize">{stage}</span>
                      <div className="flex-1 bg-slate-100 rounded-full h-2 overflow-hidden">
                        <div className="bg-gradient-to-r from-pink-400 to-orange-400 h-2 rounded-full" style={{ width: `${pct}%` }} />
                      </div>
                      <span className="text-xs text-slate-500 w-16 text-right">
                        {ms.toLocaleString()} ms
                      </span>
                    </div>
                  )
                })}
              </div>
            </Section>
          )}

          {/* ── If debug mode was OFF, nudge the user ── */}
          {!debugInfo && (
            <p className="text-xs text-slate-400 italic">
              Enable the <strong>Debug</strong> toggle before submitting to see the full pipeline trace.
            </p>
          )}

          {/* ── Full pipeline trace (only when debug_info present) ── */}
          {debugInfo && (
            <>

              {/* 0. IMAGE DESCRIPTIONS */}
              {(debugInfo.image_descriptions || []).length > 0 && (
                <Section title={`0 · Image Descriptions (GPT-4o vision) — ${debugInfo.image_descriptions.length} image(s)`} color="sky">
                  <div className="space-y-1">
                    {debugInfo.image_descriptions.map((d, i) => (
                      <div key={i} className="text-xs bg-sky-50 border border-sky-100 rounded p-2 text-slate-700">
                        <span className="text-sky-500 font-bold mr-2">IMG {i + 1}</span>{d}
                      </div>
                    ))}
                  </div>
                </Section>
              )}

              {/* 1. SIGNALS */}
              {debugInfo.signals && (
                <Section title={`1 · Signal Extraction (GPT-4o) — ${(debugInfo.signals.signals || []).length} signals`} color="violet">
                  <div className="space-y-1 text-xs">
                    {(debugInfo.signals.signals || []).map((s, i) => (
                      <SignalChip key={i} signal={s} />
                    ))}
                    {debugInfo.signals.intent && (
                      <div className="flex items-center gap-2 pt-1">
                        <span className="shrink-0 text-[10px] font-bold uppercase text-amber-600 w-20">INTENT</span>
                        <span className="text-slate-600 italic">{debugInfo.signals.intent}</span>
                      </div>
                    )}
                  </div>
                </Section>
              )}

              {/* 2. PLAN */}
              <Section title="2 · Plan Queries (GPT-4o)" color="violet">
                <Pre label="Signals sent to LLM">{debugInfo.plan_prompt_preview}</Pre>
                <div className="mt-2 space-y-1">
                  {(debugInfo.plan_queries_typed || []).map((q, i) => (
                    <div key={i} className="flex items-start gap-2 text-xs">
                      <Tag color="violet">{q.type}</Tag>
                      {q.priority && (
                        <span className={`shrink-0 text-[10px] font-bold uppercase rounded px-1.5 py-0.5 ${q.priority === 'high' ? 'bg-emerald-100 text-emerald-700' : 'bg-slate-100 text-slate-500'}`}>
                          {q.priority}
                        </span>
                      )}
                      {q.score != null && (
                        <span className="shrink-0 font-mono text-[10px] text-amber-600">
                          {q.score.toFixed(2)}
                        </span>
                      )}
                      <span className="text-slate-700">{q.query}</span>
                    </div>
                  ))}
                </div>
              </Section>

              {/* 3. SEARCH */}
              <Section
                title={`3 · Search Results (before rerank) — ${(debugInfo.search_before_rerank || []).length} results`}
                color="sky"
              >
                <ResultTable results={debugInfo.search_before_rerank} showRerank={false} />
              </Section>

              {/* 4. RERANK */}
              <Section
                title={`4 · After Rerank (top ${(debugInfo.search_after_rerank || []).length}) — MPNet cosine similarity on signals`}
                color="sky"
              >
                <ResultTable results={debugInfo.search_after_rerank} showRerank={true} />
              </Section>

              {/* 5. COMPRESS */}
              {(() => {
                const entries = debugInfo.compress_entries || []
                const kept = entries.filter(e => e.kept).length
                return (
                  <Section
                    title={`5 · Compress (GPT-4o-mini) — ${kept}/${entries.length} kept`}
                    color="amber"
                  >
                    <div className="space-y-2">
                      {entries.map((e, i) => (
                        <div key={i} className={`rounded-lg p-2 text-xs border ${e.kept ? 'bg-emerald-50 border-emerald-200' : 'bg-slate-50 border-slate-200'}`}>
                          <div className="flex items-center gap-2 mb-1">
                            <span>{e.kept ? '✅' : '✗'}</span>
                            <a
                              href={e.url}
                              target="_blank"
                              rel="noreferrer"
                              className="font-medium text-slate-700 hover:underline truncate max-w-xs"
                            >
                              {e.title}
                            </a>
                          </div>
                          <p className="text-slate-400 mb-1 italic">Snippet: {e.snippet}</p>
                          {e.kept
                            ? <p className="text-emerald-700">→ {e.result}</p>
                            : <p className="text-slate-400">→ IRRELEVANT</p>
                          }
                        </div>
                      ))}
                    </div>
                  </Section>
                )
              })()}

              {/* 6. SYNTHESIZE */}
              <Section
                title={`6 · Synthesize (GPT-4o) — ${debugInfo.synthesize_sources_count} sources fed`}
                color="indigo"
              >
                <Pre label="Prompt preview">{debugInfo.synthesize_prompt_preview}</Pre>
              </Section>

              {/* 7. GROUND */}
              <Section
                title={`7 · Groundedness + Relevance (GPT-4o-mini)${debugInfo.ground_dropped ? ` — ${debugInfo.ground_dropped} bullet(s) dropped as off-topic` : ''}`}
                color="rose"
              >
                <div className="space-y-2">
                  {(debugInfo.ground_entries || []).map((g, i) => {
                    const ok = g.supported && g.relevant !== false
                    return (
                      <div key={i} className={`rounded-lg p-2 text-xs border ${ok ? 'bg-emerald-50 border-emerald-200' : 'bg-red-50 border-red-200'}`}>
                        <div className="flex items-center gap-2 mb-0.5 flex-wrap">
                          <span>{g.supported ? '✅' : '⚠️'}</span>
                          {g.relevant === false && (
                            <span className="text-[10px] font-bold text-rose-600 bg-rose-100 rounded px-1">off-topic</span>
                          )}
                          {g.over_specific && (
                            <span className="text-[10px] font-bold text-orange-600 bg-orange-100 rounded px-1">over-specific</span>
                          )}
                          <ConfidenceBadge value={g.confidence} />
                          <span className="text-slate-700 font-medium">{g.bullet}</span>
                        </div>
                        <p className={`pl-6 ${ok ? 'text-emerald-600' : 'text-red-600'}`}>
                          {g.reason}
                        </p>
                      </div>
                    )
                  })}
                </div>
              </Section>

            </>
          )}

        </div>
      )}
    </div>
  )
}

/* ── Sub-components ─────────────────────────────────────────────────────── */

function Section({ title, children, color = 'slate' }) {
  const headerColors = {
    violet: 'text-violet-600',
    sky:    'text-orange-500',
    amber:  'text-amber-600',
    indigo: 'text-indigo-600',
    rose:   'text-rose-600',
    slate:  'text-slate-500',
  }
  return (
    <div>
      <p className={`text-xs font-semibold uppercase tracking-wide mb-2 ${headerColors[color] || headerColors.slate}`}>
        {title}
      </p>
      {children}
    </div>
  )
}

function Pre({ label, children }) {
  if (!children) return null
  return (
    <div>
      {label && <p className="text-xs text-slate-400 mb-1">{label}:</p>}
      <pre className="text-xs text-slate-600 bg-slate-50 border border-slate-100 rounded p-2 whitespace-pre-wrap break-words leading-relaxed">
        {children}
      </pre>
    </div>
  )
}

function Tag({ color, children }) {
  const colors = {
    violet: 'bg-violet-100 text-violet-700',
    sky:    'bg-orange-100 text-orange-700',
  }
  return (
    <span className={`shrink-0 text-[10px] font-bold uppercase rounded px-1.5 py-0.5 ${colors[color] || 'bg-slate-100 text-slate-600'}`}>
      {children}
    </span>
  )
}

function ConfidenceBadge({ value }) {
  const pct = Math.round((value || 0) * 100)
  const color = pct >= 80 ? 'text-emerald-600' : pct >= 50 ? 'text-amber-600' : 'text-red-500'
  return (
    <span className={`shrink-0 text-[10px] font-mono font-bold ${color}`}>
      {pct}%
    </span>
  )
}

function SignalChip({ signal }) {
  // Color by type
  const typeColors = {
    entity:  'bg-emerald-50 border-emerald-200 text-emerald-700',
    concept: 'bg-sky-50 border-sky-200 text-sky-700',
    visual:  'bg-violet-50 border-violet-200 text-violet-700',
    hashtag: 'bg-slate-50 border-slate-200 text-slate-500',
  }
  const colorClass = typeColors[signal.type] || 'bg-slate-50 border-slate-200 text-slate-600'
  const pct = Math.round((signal.importance || 0) * 100)
  const importanceColor = pct >= 80 ? 'text-emerald-600' : pct >= 50 ? 'text-amber-600' : 'text-slate-400'
  return (
    <div className="flex items-center gap-2">
      <span className={`text-[11px] border rounded px-1.5 py-0.5 ${colorClass}`}>
        {signal.text}
      </span>
      <span className="text-[10px] text-slate-400 uppercase">{signal.type}</span>
      <span className={`text-[10px] font-mono font-bold ${importanceColor}`}>{pct}%</span>
    </div>
  )
}

function SignalRow({ label, items, color }) {
  if (!items || items.length === 0) return null
  const colors = {
    emerald: 'text-emerald-700 bg-emerald-50 border-emerald-200',
    sky:     'text-orange-700 bg-orange-50 border-orange-200',
    violet:  'text-violet-700 bg-violet-50 border-violet-200',
    slate:   'text-slate-500 bg-slate-50 border-slate-200 line-through',
  }
  return (
    <div className="flex items-start gap-2">
      <span className={`shrink-0 text-[10px] font-bold uppercase w-20 pt-0.5 ${color === 'slate' ? 'text-slate-400' : `text-${color}-600`}`}>
        {label}
      </span>
      <div className="flex flex-wrap gap-1">
        {items.map((item, i) => (
          <span key={i} className={`text-[11px] border rounded px-1.5 py-0.5 ${colors[color] || colors.slate}`}>
            {item}
          </span>
        ))}
      </div>
    </div>
  )
}

function ResultTable({ results, showRerank }) {
  if (!results || results.length === 0) {
    return <p className="text-xs text-slate-400 italic">No results.</p>
  }
  return (
    <div className="space-y-1.5">
      {results.map((r, i) => (
        <div key={i} className="rounded-lg border border-slate-100 bg-slate-50 px-3 py-2 text-xs">
          <div className="flex items-center gap-2 flex-wrap">
            {/* Scores */}
            {showRerank && r.rerank_score != null && (
              <span className="font-mono text-[10px] text-violet-600 font-bold shrink-0">
                ↑{r.rerank_score.toFixed(3)}
              </span>
            )}
            {r.score != null && (
              <span className="font-mono text-[10px] text-orange-500 shrink-0">
                t:{r.score.toFixed(2)}
              </span>
            )}
            <a
              href={r.url}
              target="_blank"
              rel="noreferrer"
              className="font-medium text-slate-800 hover:underline truncate"
            >
              {r.title}
            </a>
            <span className="text-slate-400 text-[10px] truncate max-w-[160px]">{r.url}</span>
          </div>
          <p className="mt-1 text-slate-500 leading-relaxed">{r.snippet}</p>
        </div>
      ))}
    </div>
  )
}
