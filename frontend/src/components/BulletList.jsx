import React from 'react'
import CitationPopover from './CitationPopover.jsx'

/**
 * Render the bullet text, replacing [N] markers with CitationPopover components.
 */
function BulletText({ text, sources }) {
  // Split on citation markers like [1], [2], [1, 2], etc.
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
                <CitationPopover
                  key={id}
                  id={id}
                  source={sources[id - 1] || null}
                />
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
 * BulletList — renders each explanation bullet with inline citations
 * and a grounded / unverified badge.
 */
export default function BulletList({ bullets, sources }) {
  if (!bullets || bullets.length === 0) {
    return (
      <div className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-700">
        No explanation bullets were generated. The post may lack enough context in search results.
      </div>
    )
  }

  return (
    <div className="space-y-2">
      <h2 className="text-sm font-semibold text-slate-500 uppercase tracking-wide">
        Explanation
      </h2>

      <ul className="space-y-3">
        {bullets.map((bullet, idx) => {
          const isGrounded = bullet.grounded
          const confidence = bullet.grounding_confidence

          return (
            <li
              key={idx}
              className="
                flex items-start gap-3
                rounded-xl border border-slate-200 bg-white
                shadow-sm px-4 py-3
              "
            >
              {/* Bullet number */}
              <span className="flex-shrink-0 w-6 h-6 rounded-full bg-sky-50 text-sky-700
                               text-xs font-bold flex items-center justify-center mt-0.5">
                {idx + 1}
              </span>

              <div className="flex-1 min-w-0">
                {/* Bullet text with inline citations */}
                <p className="text-sm text-slate-800 leading-relaxed">
                  <BulletText text={bullet.text} sources={sources} />
                </p>

                {/* Grounding + relevance badges */}
                <div className="mt-2 flex items-center gap-1.5 flex-wrap">
                  {isGrounded ? (
                    <span className="inline-flex items-center gap-1 text-xs font-medium
                                     text-emerald-700 bg-emerald-50 border border-emerald-200
                                     rounded-full px-2 py-0.5">
                      ✅ Grounded
                      {confidence > 0 && (
                        <span className="text-emerald-500">
                          {Math.round(confidence * 100)}%
                        </span>
                      )}
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 text-xs font-medium
                                     text-amber-700 bg-amber-50 border border-amber-200
                                     rounded-full px-2 py-0.5">
                      ⚠️ Unverified
                    </span>
                  )}
                  {bullet.relevant === false && (
                    <span className="inline-flex items-center gap-1 text-xs font-medium
                                     text-rose-700 bg-rose-50 border border-rose-200
                                     rounded-full px-2 py-0.5">
                      ↗ Off-topic
                    </span>
                  )}
                  {bullet.over_specific && (
                    <span className="inline-flex items-center gap-1 text-xs font-medium
                                     text-orange-700 bg-orange-50 border border-orange-200
                                     rounded-full px-2 py-0.5">
                      🔍 Over-specific
                    </span>
                  )}
                </div>
              </div>
            </li>
          )
        })}
      </ul>
    </div>
  )
}
