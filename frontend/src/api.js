/**
 * api.js — HTTP client for the Bluesky Post Explainer backend.
 */

const API_BASE = 'http://localhost:8000'

/**
 * Call the /explain endpoint and return an ExplainResponse.
 *
 * @param {string} url        - A bsky.app post URL
 * @param {boolean} useCache  - Whether the backend should use its cache
 * @param {boolean} debug     - Whether to request full pipeline debug info
 * @returns {Promise<Object>} ExplainResponse
 * @throws {Error} with a user-friendly message
 */
export async function explainPost(url, { useCache = true, debug = false } = {}) {
  let response
  try {
    response = await fetch(`${API_BASE}/explain`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url, use_cache: useCache, debug }),
    })
  } catch (networkError) {
    throw new Error(
      'Cannot reach the backend. Make sure the server is running at localhost:8000.'
    )
  }

  if (!response.ok) {
    let detail = `HTTP ${response.status}`
    try {
      const body = await response.json()
      detail = body.detail || detail
    } catch {
      // ignore JSON parse errors
    }

    if (response.status === 404) {
      throw new Error(`Post not found: ${detail}`)
    }
    if (response.status === 422) {
      throw new Error(`Invalid URL: ${detail}`)
    }
    throw new Error(`Request failed: ${detail}`)
  }

  return response.json()
}

/**
 * Health check.
 * @returns {Promise<boolean>}
 */
export async function checkHealth() {
  try {
    const resp = await fetch(`${API_BASE}/health`)
    return resp.ok
  } catch {
    return false
  }
}
