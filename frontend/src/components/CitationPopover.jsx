import React, { useState, useRef, useEffect } from 'react'

/**
 * CitationPopover — renders a clickable [N] badge that shows a popover
 * with the source title, URL, and compressed fact text.
 */
export default function CitationPopover({ id, source }) {
  const [open, setOpen] = useState(false)
  const ref = useRef(null)

  // Close on outside click
  useEffect(() => {
    function handleOutside(e) {
      if (ref.current && !ref.current.contains(e.target)) {
        setOpen(false)
      }
    }
    if (open) {
      document.addEventListener('mousedown', handleOutside)
    }
    return () => document.removeEventListener('mousedown', handleOutside)
  }, [open])

  if (!source) return null

  return (
    <span ref={ref} className="relative inline-block mx-0.5 align-middle">
      <button
        type="button"
        onClick={() => setOpen(v => !v)}
        className="
          inline-flex items-center justify-center w-5 h-5 text-xs font-bold
          bg-orange-100 text-orange-700 rounded cursor-pointer
          hover:bg-orange-200 active:bg-orange-300 transition-colors
          focus:outline-none focus:ring-2 focus:ring-orange-400
        "
        aria-label={`View source ${id}: ${source.source_title}`}
        aria-expanded={open}
      >
        {id}
      </button>

      {open && (
        <div
          className="
            absolute z-50 bottom-full left-1/2 -translate-x-1/2 mb-2
            w-72 rounded-xl border border-slate-200 bg-white shadow-lg
            p-4 text-left
          "
          role="tooltip"
        >
          {/* Arrow */}
          <div className="absolute top-full left-1/2 -translate-x-1/2 -mt-px
                          border-8 border-transparent border-t-white drop-shadow-sm" />
          <div className="absolute top-full left-1/2 -translate-x-1/2
                          border-8 border-transparent border-t-slate-200" style={{marginTop: '-1px'}} />

          {/* Source title */}
          <p className="font-semibold text-slate-900 text-sm leading-snug mb-1 line-clamp-2">
            {source.source_title}
          </p>

          {/* URL */}
          <a
            href={source.source_url}
            target="_blank"
            rel="noopener noreferrer"
            className="text-xs text-orange-500 hover:underline break-all line-clamp-1 mb-3 block"
          >
            {source.source_url}
          </a>

          {/* Compressed fact */}
          <p className="text-xs text-slate-600 leading-relaxed border-t border-slate-100 pt-2">
            {source.fact}
          </p>

          {/* Close button */}
          <button
            type="button"
            onClick={() => setOpen(false)}
            className="absolute top-2 right-2 text-slate-400 hover:text-slate-600 text-lg leading-none"
            aria-label="Close"
          >
            &times;
          </button>
        </div>
      )}
    </span>
  )
}
