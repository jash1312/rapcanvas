import React from 'react'

const PLATFORM_META = {
  bluesky:   { icon: '🦋', label: 'Bluesky',   color: 'text-sky-500 hover:text-sky-600' },
  reddit:    { icon: '🤖', label: 'Reddit',    color: 'text-orange-500 hover:text-orange-600' },
  twitter:   { icon: '🐦', label: 'Twitter/X', color: 'text-slate-500 hover:text-slate-600' },
  instagram: { icon: '📷', label: 'Instagram', color: 'text-pink-500 hover:text-pink-600' },
}

export default function PostPreview({ post }) {
  if (!post) return null

  const date = post.created_at
    ? new Date(post.created_at).toLocaleDateString('en-US', {
        year: 'numeric', month: 'short', day: 'numeric',
        hour: '2-digit', minute: '2-digit',
      })
    : ''

  const platform = PLATFORM_META[post.platform] || PLATFORM_META.bluesky

  return (
    <div className="rounded-xl border border-slate-200 bg-white shadow-sm p-5 space-y-3">

      {/* Author row */}
      <div className="flex items-start gap-3">
        <div className="w-10 h-10 rounded-full bg-sky-100 flex items-center justify-center text-sky-600 font-bold text-sm flex-shrink-0">
          {(post.display_name || post.handle || '?')[0].toUpperCase()}
        </div>

        <div className="flex-1 min-w-0">
          {post.display_name && (
            <p className="font-semibold text-slate-900 truncate">{post.display_name}</p>
          )}
          <p className="text-sm text-slate-500 truncate">@{post.handle}</p>
        </div>

        {/* Platform badge + link */}
        <a
          href={post.url}
          target="_blank"
          rel="noopener noreferrer"
          className={`flex items-center gap-1 flex-shrink-0 text-sm font-medium ${platform.color}`}
          title={`View on ${platform.label}`}
        >
          <span className="text-xl">{platform.icon}</span>
          <span className="text-xs hidden sm:inline">{platform.label}</span>
        </a>
      </div>

      {/* Post text */}
      <p className="text-slate-800 whitespace-pre-wrap leading-relaxed">{post.text}</p>

      {/* Images */}
      {post.images && post.images.length > 0 && (
        <div className={`grid gap-2 ${post.images.length === 1 ? 'grid-cols-1' : 'grid-cols-2'}`}>
          {post.images.map((img, idx) =>
            img.url && (
              <img
                key={idx}
                src={img.url}
                alt={img.alt_text || `Image ${idx + 1}`}
                className="rounded-lg w-full object-cover max-h-64"
                onError={e => { e.currentTarget.style.display = 'none' }}
              />
            )
          )}
        </div>
      )}

      {/* Video thumbnail */}
      {post.videos && post.videos.length > 0 && (
        <div className="space-y-2">
          {post.videos.map((v, idx) =>
            v.thumbnail_url ? (
              <div key={idx} className="relative">
                <img
                  src={v.thumbnail_url}
                  alt={v.alt_text || `Video ${idx + 1}`}
                  className="rounded-lg w-full object-cover max-h-64"
                  onError={e => { e.currentTarget.style.display = 'none' }}
                />
                <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
                  <span className="bg-black/50 rounded-full p-3 text-white text-2xl">▶</span>
                </div>
                {v.duration_seconds && (
                  <span className="absolute bottom-2 right-2 bg-black/70 text-white text-xs rounded px-1.5 py-0.5">
                    {Math.floor(v.duration_seconds / 60)}:{String(v.duration_seconds % 60).padStart(2, '0')}
                  </span>
                )}
              </div>
            ) : (
              <div key={idx} className="rounded-lg bg-slate-100 border border-slate-200 px-3 py-2 text-xs text-slate-500 flex items-center gap-2">
                <span>🎬</span> Video post (no thumbnail)
              </div>
            )
          )}
        </div>
      )}

      {/* Quoted post */}
      {post.quoted_post && (
        <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 space-y-1">
          <p className="text-xs font-medium text-slate-500">
            Quoting @{post.quoted_post.handle}
            {post.quoted_post.display_name && ` (${post.quoted_post.display_name})`}
          </p>
          <p className="text-sm text-slate-700 line-clamp-4">{post.quoted_post.text}</p>
        </div>
      )}

      {date && <p className="text-xs text-slate-400">{date}</p>}
    </div>
  )
}
