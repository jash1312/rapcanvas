import React, { useState } from 'react'

const PLATFORM_PATTERNS = [
  { re: /^https?:\/\/bsky\.app\/profile\/[^/]+\/post\/[^/?#]+/, label: 'Bluesky' },
  { re: /^https?:\/\/(?:www\.)?reddit\.com\/r\/[^/]+\/comments\/[^/?#]+/, label: 'Reddit' },
  { re: /^https?:\/\/(?:www\.)?(?:twitter|x)\.com\/[^/]+\/status\/\d+/, label: 'Twitter/X' },
  { re: /^https?:\/\/(?:www\.)?instagram\.com\/(?:p|reel|tv)\/[^/?#]+/, label: 'Instagram' },
]

const EXAMPLES = [
  { platform: 'Bluesky',   url: 'https://bsky.app/profile/.../post/...' },
  { platform: 'Reddit',    url: 'https://www.reddit.com/r/.../comments/...' },
  { platform: 'Twitter/X', url: 'https://x.com/.../status/...' },
]

function detectPlatform(value) {
  for (const { re, label } of PLATFORM_PATTERNS) {
    if (re.test(value.trim())) return label
  }
  return null
}

const PLATFORM_COLORS = {
  'Bluesky':   'bg-sky-100 text-sky-700',
  'Reddit':    'bg-orange-100 text-orange-700',
  'Twitter/X': 'bg-slate-100 text-slate-700',
  'Instagram': 'bg-pink-100 text-pink-700',
}

export default function UrlInput({ onSubmit, isLoading }) {
  const [url, setUrl] = useState('')
  const [validationError, setValidationError] = useState('')

  const detected = detectPlatform(url)

  function validate(value) {
    if (!value.trim()) return 'Please enter a post URL.'
    if (!detectPlatform(value)) {
      return 'Supported: Bluesky, Reddit, Twitter/X, Instagram.'
    }
    return ''
  }

  function handleChange(e) {
    setUrl(e.target.value)
    if (validationError) setValidationError('')
  }

  function handleSubmit(e) {
    e.preventDefault()
    const err = validate(url)
    if (err) { setValidationError(err); return }
    onSubmit(url.trim())
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-2">
      <label htmlFor="post-url" className="block text-sm font-medium text-slate-700">
        Post URL
      </label>

      <div className="flex gap-2">
        <div className="relative flex-1">
          <input
            id="post-url"
            type="text"
            value={url}
            onChange={handleChange}
            placeholder="Paste a Bluesky, Reddit, Twitter/X, or Instagram post URL…"
            disabled={isLoading}
            className={`
              w-full rounded-lg border px-3 py-2 text-sm shadow-sm pr-24
              focus:outline-none focus:ring-2 focus:ring-sky-500
              disabled:opacity-60 disabled:cursor-not-allowed
              ${validationError ? 'border-red-400 bg-red-50' : 'border-orange-200 bg-white focus:ring-orange-400'}
            `}
            aria-describedby={validationError ? 'url-error' : undefined}
          />
          {detected && (
            <span className={`
              absolute right-2 top-1/2 -translate-y-1/2
              text-[11px] font-semibold rounded px-1.5 py-0.5
              ${PLATFORM_COLORS[detected] || 'bg-slate-100 text-slate-600'}
            `}>
              {detected}
            </span>
          )}
        </div>

        <button
          type="submit"
          disabled={isLoading || !url.trim()}
          className="
            px-4 py-2 rounded-lg text-sm font-semibold text-white
            bg-gradient-to-r from-pink-500 to-orange-400
            hover:from-pink-600 hover:to-orange-500
            active:from-pink-700 active:to-orange-600
            disabled:opacity-50 disabled:cursor-not-allowed
            transition-all shadow-sm whitespace-nowrap
          "
        >
          {isLoading ? (
            <span className="flex items-center gap-2">
              <svg className="animate-spin h-4 w-4" viewBox="0 0 24 24" fill="none">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8z" />
              </svg>
              Explaining...
            </span>
          ) : 'Explain'}
        </button>
      </div>

      {validationError && (
        <p id="url-error" className="text-xs text-red-600" role="alert">
          {validationError}
        </p>
      )}

      {/* Platform hint row */}
      <div className="flex flex-wrap gap-x-4 gap-y-1 select-none pointer-events-none">
        {EXAMPLES.map(({ platform }) => (
          <span key={platform} className="text-xs text-slate-400 flex items-center gap-1">
            <span className={`text-[10px] font-semibold rounded px-1.5 py-0.5 ${PLATFORM_COLORS[platform] || 'bg-slate-100 text-slate-500'}`}>
              {platform}
            </span>
          </span>
        ))}
      </div>
    </form>
  )
}
