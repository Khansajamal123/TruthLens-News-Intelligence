const API_BASE = import.meta.env.VITE_API_URL || (import.meta.env.DEV ? 'http://127.0.0.1:8000' : '')

export async function api(path, options = {}) {
  const token = localStorage.getItem('truthlens-token')
  const headers = { 'Content-Type': 'application/json', ...(options.headers || {}) }
  if (token) headers.Authorization = `Bearer ${token}`

  const response = await fetch(`${API_BASE}${path}`, { ...options, headers })
  const payload = await response.json().catch(() => ({}))
  if (!response.ok) {
    const detail = payload.detail
    throw new Error(Array.isArray(detail) ? detail.map((item) => item.msg).join(', ') : detail || 'The request could not be completed.')
  }
  return payload
}

export const signIn = (email, password) =>
  api('/api/auth/login', { method: 'POST', body: JSON.stringify({ email, password }) })

export const signUp = (email, display_name, password) =>
  api('/api/auth/register', { method: 'POST', body: JSON.stringify({ email, display_name, password }) })

export const googleLogin = (credential) =>
  api('/api/auth/google', { method: 'POST', body: JSON.stringify({ credential }) })

export const analyze = (payload) =>
  api('/api/analyze', { method: 'POST', body: JSON.stringify(payload) })

export const analyzeUrl = (url, inputMode, modelId) => {
  const query = new URLSearchParams({ url, input_mode: inputMode })
  if (modelId) query.set('model_id', modelId)
  return api(`/api/analyze-url?${query}`, { method: 'POST' })
}
