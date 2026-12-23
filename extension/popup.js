const analyzeButton = document.querySelector('#analyze')
const status = document.querySelector('#status')
const resultPanel = document.querySelector('#result')

function showError(message) {
  status.textContent = message
}

analyzeButton.addEventListener('click', async () => {
  analyzeButton.disabled = true
  resultPanel.hidden = true
  status.textContent = 'Reading the current article…'
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true })
    if (!tab?.id) throw new Error('No active browser tab was found.')
    const [extraction] = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: () => {
        const article = document.querySelector('article, main, [role="main"]')
        const content = (article?.innerText || document.body?.innerText || '').trim().slice(0, 30000)
        return {
          headline: document.querySelector('h1')?.innerText?.trim() || document.title || '',
          content,
          url: window.location.href,
        }
      },
    })
    const article = extraction?.result
    if (!article?.content) throw new Error('No readable article text was found on this page.')

    status.textContent = 'Analyzing with the configured TruthLens model…'
    const response = await fetch('http://127.0.0.1:8000/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        headline: article.headline.slice(0, 500),
        content: article.content,
        input_mode: 'fulltext',
        language: 'auto',
        source_url: article.url.slice(0, 2000),
      }),
    })
    const payload = await response.json().catch(() => ({}))
    if (!response.ok) {
      const detail = Array.isArray(payload.detail)
        ? payload.detail.map((item) => item.msg).join(', ')
        : payload.detail
      throw new Error(detail || 'The analysis request could not be completed.')
    }

    document.querySelector('#prediction').textContent = payload.prediction
    document.querySelector('#probability').textContent =
      `${(Number(payload.probability_real) * 100).toFixed(1)}%`
    resultPanel.hidden = false
    status.textContent = ''
  } catch (error) {
    showError(error.message || 'Could not analyze this page.')
  } finally {
    analyzeButton.disabled = false
  }
})
