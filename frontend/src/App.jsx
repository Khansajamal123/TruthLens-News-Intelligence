import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from 'react'
import {
  Activity, ArrowDownToLine, ArrowRight, BarChart3, Bookmark, Check, ChevronDown,
  CircleHelp, Clock3, FileImage, FileSearch, Globe2, LayoutDashboard, Link2,
  LoaderCircle, LogIn, LogOut, Menu, Newspaper, Search, ShieldCheck, Sparkles,
  Upload, UserRound, X,
} from 'lucide-react'
import { analyze, analyzeUrl, api, googleLogin, signIn, signUp } from './api'
import './App.css'

const Plot = lazy(() => import('react-plotly.js'))

const navigation = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'analyzer', label: 'News analysis', icon: FileSearch },
  { id: 'results', label: 'Analysis results', icon: Activity },
  { id: 'performance', label: 'Model performance', icon: BarChart3 },
  { id: 'history', label: 'Analysis history', icon: Clock3 },
]

const emptyDashboard = {
  total_analyzed: 0,
  potentially_misleading: 0,
  likely_reliable_style: 0,
  recent: [],
  performance: [],
  models_available: [],
}

function formatPercent(value) {
  return value === null || value === undefined || value === '' || !Number.isFinite(Number(value))
    ? '—'
    : `${(Number(value) * 100).toFixed(1)}%`
}

function PlotFrame({ data, layout, className = '' }) {
  return (
    <Suspense fallback={<div className="loading-state"><LoaderCircle className="spin" /> Loading chart…</div>}>
      <Plot
        className={`plot ${className}`}
        data={data}
        layout={{
          autosize: true,
          paper_bgcolor: 'transparent',
          plot_bgcolor: 'transparent',
          font: { color: '#91a5bd', family: 'Inter, Segoe UI, sans-serif', size: 11 },
          margin: { l: 38, r: 18, t: 18, b: 42 },
          xaxis: { gridcolor: '#1e3148', zerolinecolor: '#31445b' },
          yaxis: { gridcolor: '#1e3148', zerolinecolor: '#31445b' },
          ...layout,
        }}
        config={{ displayModeBar: false, responsive: true }}
        useResizeHandler
        style={{ width: '100%', height: '100%' }}
      />
    </Suspense>
  )
}

function App() {
  const [page, setPage] = useState('dashboard')
  const [dashboard, setDashboard] = useState(emptyDashboard)
  const [models, setModels] = useState([])
  const [analysisMode, setAnalysisMode] = useState('heuristics')
  const [modelMessage, setModelMessage] = useState('')
  const [user, setUser] = useState(null)
  const [apiReady, setApiReady] = useState(true)
  const [notice, setNotice] = useState('')
  const [busy, setBusy] = useState(false)
  const [latest, setLatest] = useState(null)
  const [compareResults, setCompareResults] = useState(null)
  const [authMode, setAuthMode] = useState('login')
  const [mobileNav, setMobileNav] = useState(false)

  const refresh = useCallback(async () => {
    try {
      const [summary, modelData] = await Promise.all([api('/api/dashboard'), api('/api/models')])
      setDashboard(summary)
      setModels(modelData.items || [])
      setAnalysisMode(modelData.mode || 'heuristics')
      setModelMessage(modelData.message || '')
      setApiReady(true)
    } catch (error) {
      setApiReady(false)
      setNotice(error.message)
    }
  }, [])

  useEffect(() => {
    refresh()
    const token = localStorage.getItem('truthlens-token')
    if (token) {
      api('/api/auth/me')
        .then(setUser)
        .catch(() => {
          localStorage.removeItem('truthlens-token')
          setUser(null)
        })
    }
  }, [refresh])

  const currentLabel = navigation.find((item) => item.id === page)?.label || 'Your profile'
  const availableForMode = useMemo(() => models, [models])

  async function handleAnalyze(form, compare = false) {
    setNotice('')
    setBusy(true)
    try {
      const shared = {
        headline: form.headline.trim(),
        content: form.content.trim(),
        language: form.language,
        model_id: form.modelId || null,
      }
      if (form.source === 'url') {
        const result = await analyzeUrl(form.url.trim(), form.inputMode, form.modelId || undefined)
        setLatest(result)
        setCompareResults(null)
      } else if (compare) {
        if (!shared.headline || !shared.content) {
          throw new Error('Add both a headline and the full article to compare them.')
        }
        const [headline, fulltext] = await Promise.all([
          analyze({ ...shared, input_mode: 'headline' }),
          analyze({ ...shared, input_mode: 'fulltext' }),
        ])
        setCompareResults({ headline, fulltext })
        setLatest(fulltext)
      } else {
        const result = await analyze({ ...shared, input_mode: form.inputMode })
        setLatest(result)
        setCompareResults(null)
      }
      setPage('results')
      await refresh()
    } catch (error) {
      setNotice(error.message)
    } finally {
      setBusy(false)
    }
  }

  async function handleAuth(values) {
    setBusy(true)
    setNotice('')
    try {
      const result = authMode === 'login'
        ? await signIn(values.email, values.password)
        : await signUp(values.email, values.displayName, values.password)
      localStorage.setItem('truthlens-token', result.token)
      setUser(result.user)
      await refresh()
      setNotice('You are signed in. Your analyses can now be saved to your private history.')
    } catch (error) {
      setNotice(error.message)
    } finally {
      setBusy(false)
    }
  }

  function signOut() {
    localStorage.removeItem('truthlens-token')
    setUser(null)
    setNotice('Signed out.')
    setPage('dashboard')
  }

  async function setSaved(analysis, saved) {
    if (!user || !analysis?.id) return
    try {
      await api(`/api/history/${analysis.id}/saved`, {
        method: 'PATCH',
        body: JSON.stringify({ saved }),
      })
      if (latest?.id === analysis.id) {
        setLatest({ ...latest, saved })
      }
      await refresh()
    } catch (error) {
      setNotice(error.message)
    }
  }

  const activePage = () => {
    if (page === 'dashboard') return <Dashboard data={dashboard} setPage={setPage} />
    if (page === 'analyzer') {
      return <Analyzer models={availableForMode} analysisMode={analysisMode} modelMessage={modelMessage} busy={busy} onAnalyze={handleAnalyze} />
    }
    if (page === 'results') {
      return <Results result={latest} comparison={compareResults} user={user} onSave={setSaved} setPage={setPage} />
    }
    if (page === 'performance') return <Performance data={dashboard.performance} models={models} />
    if (page === 'history') return <History user={user} setLatest={setLatest} setPage={setPage} setNotice={setNotice} />
    return (
      <Profile
        key={user?.id || 'guest'}
        user={user}
        authMode={authMode}
        setAuthMode={setAuthMode}
        busy={busy}
        onAuth={handleAuth}
        onSignOut={signOut}
        setUser={setUser}
        setNotice={setNotice}
        setBusy={setBusy}
      />
    )
  }

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileNav ? 'sidebar-open' : ''}`}>
        <a className="brand" href="#" onClick={(event) => { event.preventDefault(); setPage('dashboard') }}>
          <span className="brand-mark"><ShieldCheck size={23} /></span>
          <span><strong>TruthLens</strong><small>NEWS INTELLIGENCE</small></span>
        </a>
        <div className="nav-caption">WORKSPACE</div>
        <nav className="side-nav" aria-label="Main navigation">
          {navigation.map(({ id, label, icon: Icon }) => (
            <button key={id} className={`nav-item ${page === id ? 'active' : ''}`} onClick={() => { setPage(id); setMobileNav(false) }}>
              <Icon size={18} strokeWidth={1.8} /><span>{label}</span>
              {id === 'results' && latest && <span className="nav-dot" />}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="sidebar-note">
            <div className="note-icon"><CircleHelp size={17} /></div>
            <strong>Evidence, not verdicts</strong>
            <p>AI signals help guide a closer look. They do not prove a claim true or false.</p>
          </div>
          <button className={`profile-shortcut ${page === 'profile' ? 'active' : ''}`} onClick={() => { setPage('profile'); setMobileNav(false) }}>
            <span className="avatar">{user ? user.display_name.slice(0, 1).toUpperCase() : <UserRound size={17} />}</span>
            <span className="profile-shortcut-text"><strong>{user?.display_name || 'Guest workspace'}</strong><small>{user?.email || 'Sign in to save analyses'}</small></span>
            {user ? <LogOut size={15} onClick={(event) => { event.stopPropagation(); signOut() }} /> : <LogIn size={15} />}
          </button>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <button className="mobile-menu icon-button" aria-label="Open navigation" onClick={() => setMobileNav(!mobileNav)}><Menu size={19} /></button>
          <div className="breadcrumbs"><span>Workspace</span><span className="crumb-slash">/</span><strong>{currentLabel}</strong></div>
          <div className="topbar-actions">
            <span className={`api-status ${apiReady ? 'online' : 'offline'}`}><i />{apiReady ? 'API connected' : 'API offline'}</span>
            <button className="top-profile" onClick={() => setPage('profile')}>
              <span className="avatar">{user ? user.display_name.slice(0, 1).toUpperCase() : <UserRound size={15} />}</span>
              <ChevronDown size={14} />
            </button>
          </div>
        </header>
        <div className="page-content">
          {notice && <div className="notice" role="status"><span>{notice}</span><button aria-label="Dismiss" onClick={() => setNotice('')}><X size={16} /></button></div>}
          {!apiReady && <div className="api-offline-card"><strong>TruthLens API is not running.</strong><span>Start it with <code>python -m uvicorn backend.main:app --reload</code> from the project directory.</span></div>}
          {activePage()}
        </div>
        <footer className="footer-note"><ShieldCheck size={14} /> TruthLens provides research signals, not factual verdicts. Always check original sources.</footer>
      </main>
    </div>
  )
}

function PageHeading({ eyebrow, title, description, action }) {
  return (
    <div className="page-heading">
      <div><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{description}</p></div>
      {action}
    </div>
  )
}

function Dashboard({ data, setPage }) {
  const scores = (data.performance || []).filter((item) => Number.isFinite(Number(item.macro_f1)))
  const chart = scores.length ? [{
    type: 'bar',
    x: scores.map((item) => item.experiment),
    y: scores.map((item) => Number(item.macro_f1)),
    marker: { color: scores.map((_, index) => index % 2 ? '#36b7ff' : '#5579ff'), line: { color: '#75caff', width: 1 } },
    text: scores.map((item) => Number(item.macro_f1).toFixed(2)),
    textposition: 'outside',
    hovertemplate: '%{x}<br>Macro-F1: %{y:.3f}<extra></extra>',
  }] : []

  return (
    <>
      <PageHeading eyebrow="OVERVIEW" title="Good to see you." description="A clear view of your activity and free language indicators—no paid classifier." action={<button className="button primary" onClick={() => setPage('analyzer')}><Sparkles size={16} /> New analysis</button>} />
      <section className="metric-grid">
        <MetricCard label="Articles analyzed" value={data.total_analyzed} hint="In your workspace" icon={FileSearch} tone="blue" />
        <MetricCard label="Potential risk signals" value={data.potentially_misleading} hint="Past classifier results only" icon={Activity} tone="red" />
        <MetricCard label="Reliable-style predictions" value={data.likely_reliable_style} hint="Past classifier results only" icon={ShieldCheck} tone="green" />
        <MetricCard label="Analysis mode" value="Free signals" hint="No paid inference provider" icon={BarChart3} tone="purple" />
      </section>
      <section className="dashboard-grid">
        <div className="panel chart-panel">
          <div className="panel-heading"><div><h2>Model benchmark</h2><p>Macro-F1 on the held-out test split</p></div><button className="text-button" onClick={() => setPage('performance')}>View details <ArrowRight size={14} /></button></div>
          {chart.length
            ? <PlotFrame data={chart} layout={{ height: 280, yaxis: { range: [0, 1], title: 'Macro-F1', gridcolor: '#1e3148' }, xaxis: { gridcolor: '#1e3148' }, margin: { l: 48, r: 12, t: 24, b: 44 }, showlegend: false }} />
            : <EmptyState icon={BarChart3} title="No benchmark results yet" text="Train the project models on the real dataset to populate this chart. Dummy-data scores are intentionally not shown." />}
        </div>
        <div className="panel activity-panel">
          <div className="panel-heading"><div><h2>Recent activity</h2><p>Your latest saved analyses</p></div><button className="icon-button" aria-label="Open history" onClick={() => setPage('history')}><ArrowRight size={17} /></button></div>
          {data.recent?.length
            ? <div className="activity-list">{data.recent.map((item) => <ActivityRow key={item.id} item={item} />)}</div>
            : <EmptyState icon={Clock3} title="Nothing here yet" text="Start with a headline, article, or social post." />}
        </div>
      </section>
      <section className="callout-row">
        <div className="callout-icon"><Globe2 size={20} /></div>
        <div><strong>Built for careful reading</strong><p>Review language patterns and consult original sources. These free indicators do not verify facts.</p></div>
        <button className="button secondary" onClick={() => setPage('analyzer')}>Analyze content <ArrowRight size={15} /></button>
      </section>
    </>
  )
}

function MetricCard({ label, value, hint, icon: Icon, tone }) {
  return <article className="metric-card"><div className={`metric-icon ${tone}`}><Icon size={19} /></div><div className="metric-value">{value}</div><div className="metric-label">{label}</div><div className="metric-hint">{hint}</div></article>
}

function EmptyState({ icon: Icon, title, text }) {
  return <div className="empty-state"><span className="empty-icon"><Icon size={21} /></span><strong>{title}</strong><p>{text}</p></div>
}

function ActivityRow({ item }) {
  const time = new Date(item.created_at).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })
  const hasClassifierPrediction = item.probability_real !== null && item.probability_real !== undefined
  const flagged = hasClassifierPrediction && item.probability_real < 0.5
  return <div className="activity-row"><span className={`status-mark ${hasClassifierPrediction ? flagged ? 'risk' : 'safe' : 'neutral'}`}><Activity size={14} /></span><div className="activity-copy"><strong>{item.headline || item.content?.slice(0, 90) || 'Untitled analysis'}</strong><small>{time} · {hasClassifierPrediction ? item.model_id : 'Free heuristic signals'}</small></div><span className={`pill ${hasClassifierPrediction ? flagged ? 'pill-risk' : 'pill-safe' : 'pill-neutral'}`}>{hasClassifierPrediction ? flagged ? 'Review' : 'Classifier result' : 'Heuristics'}</span></div>
}

function Analyzer({ models, analysisMode, modelMessage, busy, onAnalyze }) {
  const [source, setSource] = useState('text')
  const [headline, setHeadline] = useState('')
  const [content, setContent] = useState('')
  const [url, setUrl] = useState('')
  const [inputMode, setInputMode] = useState('fulltext')
  const [language, setLanguage] = useState('auto')
  const [modelId, setModelId] = useState('')
  const [imageName, setImageName] = useState('')
  const [ocrBusy, setOcrBusy] = useState(false)
  const [ocrProgress, setOcrProgress] = useState(0)
  const [ocrError, setOcrError] = useState('')
  const remaining = Math.max(0, 30000 - content.length)
  const heuristicsOnly = analysisMode === 'heuristics'
  const hasModelForMode = models.some((model) => model.setting === inputMode)
  const canCompare = !heuristicsOnly && models.some((model) => model.setting === 'headline')
    && models.some((model) => model.setting === 'fulltext')
  const modelNotice = modelMessage || (!heuristicsOnly && !hasModelForMode
    ? inputMode === 'headline'
      ? 'No available model supports headline-only analysis. Choose Full article / post.'
      : 'No available model supports full-article analysis with the current setup.'
    : '')

  async function handleImageChange(event) {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (!file) return
    if (!file.type.startsWith('image/')) {
      setOcrError('Choose an image file such as PNG, JPEG, or WebP.')
      return
    }
    if (file.size > 8 * 1024 * 1024) {
      setOcrError('Images must be 8 MB or smaller.')
      return
    }

    setOcrError('')
    setImageName(file.name)
    setContent('')
    setOcrBusy(true)
    setOcrProgress(0)
    let worker
    try {
      const ocrLanguage = language === 'ur' ? 'urd' : 'eng'
      const { createWorker } = await import('tesseract.js')
      worker = await createWorker(ocrLanguage, 1, {
        logger: (message) => {
          if (message.status === 'recognizing text') {
            setOcrProgress(Math.round(message.progress * 100))
          }
        },
      })
      const result = await worker.recognize(file)
      if (!result.data.text.trim()) {
        throw new Error('No readable text was found. Try a clearer screenshot or paste the text instead.')
      }
      setContent(result.data.text.slice(0, 30000))
      setInputMode('fulltext')
    } catch (error) {
      setOcrError(error.message || 'OCR could not read this image.')
    } finally {
      if (worker) await worker.terminate()
      setOcrBusy(false)
    }
  }

  return (
    <>
      <PageHeading eyebrow="NEWS INTELLIGENCE" title="Analyze a story" description={heuristicsOnly ? 'Review free language indicators. They do not determine whether a story is true or false.' : 'Paste an article, headline, or post. We’ll show model signals, influential terms, and what still needs human verification.'} />
      <div className="analyzer-layout">
        <section className="panel analyzer-panel">
          <div className="source-tabs" role="tablist" aria-label="Content input type">
            <button className={source === 'text' ? 'selected' : ''} onClick={() => setSource('text')}><Newspaper size={16} /> Text analysis</button>
            <button className={source === 'url' ? 'selected' : ''} onClick={() => setSource('url')}><Link2 size={16} /> Article URL</button>
            <button className={source === 'image' ? 'selected' : ''} onClick={() => setSource('image')}><FileImage size={16} /> Screenshot OCR</button>
          </div>
          {modelNotice && <div className="feature-warning"><CircleHelp size={15} /><span>{modelNotice}</span></div>}
          {source === 'url' ? (
            <label className="field-label">Public article URL
              <input value={url} onChange={(event) => setUrl(event.target.value)} placeholder="https://news-site.com/article" type="url" maxLength={2000} />
              <small>Only public HTTP/HTTPS article pages are fetched. Redirects and private-network URLs are blocked.</small>
            </label>
          ) : (
            <>
              {source === 'image' && (
                <>
                  <label className="image-upload">
                    <input type="file" accept="image/*" onChange={handleImageChange} disabled={ocrBusy} />
                    <span className="image-upload-icon">{ocrBusy ? <LoaderCircle className="spin" size={19} /> : <Upload size={19} />}</span>
                    <strong>{ocrBusy ? `Reading screenshot… ${ocrProgress}%` : imageName || 'Choose a screenshot'}</strong>
                    <small>{ocrBusy ? 'Text is being recognized locally in your browser' : 'PNG, JPEG, or WebP · up to 8 MB · OCR runs in your browser'}</small>
                  </label>
                  {ocrError && <p className="ocr-error" role="alert">{ocrError}</p>}
                </>
              )}
              <label className="field-label">Headline <span className="optional">Optional for full-article analysis</span>
                <input value={headline} onChange={(event) => setHeadline(event.target.value)} maxLength={500} placeholder="Paste or type the headline" />
              </label>
              <label className="field-label">{source === 'image' ? 'Recognized text (review and edit before analysis)' : 'Article or social post'}
                <textarea value={content} onChange={(event) => setContent(event.target.value)} maxLength={30000} rows={10} placeholder="Paste the full article, claim, or social media post here…" />
                <small className="counter">{content.length.toLocaleString()} / 30,000 characters · {remaining.toLocaleString()} remaining</small>
              </label>
            </>
          )}
          <div className="options-grid">
            {!heuristicsOnly && <label className="field-label">Input for model
              <select value={inputMode} onChange={(event) => setInputMode(event.target.value)}>
                <option value="headline">Headline only</option>
                <option value="fulltext">Full article / post</option>
              </select>
            </label>}
            <label className="field-label">Language
              <select value={language} onChange={(event) => setLanguage(event.target.value)}>
                <option value="auto">Auto-detect</option>
                <option value="en">English</option>
                <option value="ur" disabled={heuristicsOnly}>Urdu (English heuristics unavailable)</option>
              </select>
            </label>
          </div>
          {!heuristicsOnly && <label className="field-label">Research model
            <select value={modelId} onChange={(event) => setModelId(event.target.value)}>
              <option value="">Best available for this input</option>
              {models.filter((model) => model.setting === inputMode).map((model) => <option key={model.id} value={model.id}>{model.label}</option>)}
            </select>
          </label>}
          <div className="analyze-actions">
            <button className="button primary button-large" disabled={busy || ocrBusy || (!heuristicsOnly && !hasModelForMode) || (source === 'url' ? !url.trim() : !headline.trim() && !content.trim())} onClick={() => onAnalyze({ source, url, headline, content, inputMode, language, modelId })}>
              {busy ? <LoaderCircle className="spin" size={17} /> : <Sparkles size={17} />}{busy ? 'Analyzing…' : 'Analyze content'}
            </button>
            {source !== 'url' && <button className="button secondary" disabled={busy || ocrBusy || !canCompare || !headline.trim() || !content.trim()} title={!canCompare ? 'Comparison requires trained classifiers for both headline and full-article inputs.' : ''} onClick={() => onAnalyze({ source, url, headline, content, inputMode, language, modelId }, true)}>Compare headline & article</button>}
          </div>
          <p className="disclaimer"><ShieldCheck size={14} />{heuristicsOnly ? 'This deployment uses simple text heuristics only. It does not call Hugging Face or another inference provider, and it does not produce a true/false verdict.' : 'Predictions reflect learned patterns, not proof of truth or deception.'}</p>
        </section>
        <aside className="panel analyzer-aside">
          <div className="aside-heading"><span className="aside-icon"><Sparkles size={17} /></span><div><h2>What you’ll get</h2><p>Transparent analysis, not a verdict</p></div></div>
          <ul className="feature-list">
            {heuristicsOnly
              ? <li><Check size={15} /><span><b>Free language indicators</b><small>Sentiment, sensational wording, topic keywords, and headline overlap</small></span></li>
              : <li><Check size={15} /><span><b>Model estimate</b><small>Probability and the specific trained model used</small></span></li>}
            {!heuristicsOnly && <li><Check size={15} /><span><b>Word-level signals</b><small>Available only for models that provide term attribution</small></span></li>}
            <li><Check size={15} /><span><b>Language indicators</b><small>Sentiment, clickbait, emotional tone and topic heuristics</small></span></li>
            <li><Check size={15} /><span><b>Original-source reminder</b><small>External fact-check services are not used in free mode</small></span></li>
          </ul>
          <div className="feature-warning"><CircleHelp size={15} /><span>{heuristicsOnly ? 'English-only keyword lists are used. Urdu text is not analyzed.' : 'Urdu classification requires an Urdu-trained model. This workspace will not apply English checkpoints to Urdu.'}</span></div>
          <div className="aside-count"><span>{heuristicsOnly ? 'Analysis mode' : 'Models available'}</span><strong>{heuristicsOnly ? 'Free signals' : models.length}</strong></div>
        </aside>
      </div>
    </>
  )
}

function Results({ result, comparison, user, onSave, setPage }) {
  if (!result) {
    return <><PageHeading eyebrow="ANALYSIS" title="Analysis results" description="Run an analysis to review language signals and evidence." /><EmptyState icon={FileSearch} title="No analysis selected" text="Submit a story to review its result." /><button className="button primary" onClick={() => setPage('analyzer')}>Start analysis</button></>
  }
  const finding = result.findings || result
  const probabilityValue = result.probability_real ?? finding.probability_real
  const hasClassifierPrediction = probabilityValue !== null && probabilityValue !== undefined && Number.isFinite(Number(probabilityValue))
  const probability = hasClassifierPrediction ? Number(probabilityValue) : null
  const flagged = hasClassifierPrediction && probability < 0.5
  const evidence = finding.external_evidence || {}
  const source = finding.source || {}
  const signals = finding.signals || {}
  const explanations = finding.explanations || []
  const plotData = explanations.length ? [{
    type: 'bar',
    orientation: 'h',
    y: explanations.map((item) => item.term).reverse(),
    x: explanations.map((item) => item.contribution).reverse(),
    marker: { color: explanations.map((item) => item.contribution >= 0 ? '#31b8a0' : '#f27979').reverse() },
    hovertemplate: '%{y}<br>Contribution: %{x:.3f}<extra></extra>',
  }] : []
  return (
    <>
      <PageHeading eyebrow="ANALYSIS RESULTS" title="Story signals" description={hasClassifierPrediction ? 'Read the model output alongside its limitations and independent evidence.' : 'Review simple language indicators; they do not determine whether the story is true or false.'} action={<button className="button secondary" onClick={() => window.print()}><ArrowDownToLine size={16} /> Save report as PDF</button>} />
      {comparison && <section className="panel comparison-panel"><div className="panel-heading"><div><h2>Headline vs. full article</h2><p>Two separate model runs; lexical overlap does not establish accuracy.</p></div></div><div className="compare-grid">{[['Headline', comparison.headline], ['Full article', comparison.fulltext]].map(([label, item]) => <div className="compare-card" key={label}><span>{label}</span><strong className={item.probability_real == null ? '' : item.probability_real < 0.5 ? 'text-risk' : 'text-safe'}>{item.findings?.prediction || item.prediction}</strong><small>{item.probability_real == null ? 'No classifier verdict' : `P(likely real style): ${formatPercent(item.probability_real)}`}</small></div>)}</div></section>}
      <section className="result-grid">
        <div className={`panel verdict-panel ${hasClassifierPrediction ? flagged ? 'verdict-risk' : 'verdict-safe' : 'verdict-neutral'}`}>
          <div className="verdict-top"><span className="verdict-ring">{hasClassifierPrediction ? flagged ? <Activity size={31} /> : <ShieldCheck size={31} /> : <Sparkles size={31} />}</span><div><div className="eyebrow">{hasClassifierPrediction ? 'MODEL ESTIMATE' : 'FREE HEURISTIC SIGNALS'}</div><h2>{finding.prediction || result.prediction}</h2><p>{finding.model?.label || result.model_id || 'Research model'}</p></div></div>
          {hasClassifierPrediction
            ? <>
                <div className="score-row"><span>Probability of real-style language</span><strong>{formatPercent(probability)}</strong></div>
                <div className="score-track"><span style={{ width: `${Math.min(100, Math.max(0, probability * 100))}%` }} /></div>
                <div className="score-ends"><span>Potentially misleading style</span><span>Likely reliable style</span></div>
                <div className="warning-line"><CircleHelp size={15} /> This is a statistical writing-pattern score, not a fact-check.</div>
              </>
            : <div className="warning-line"><CircleHelp size={15} /> No true/false prediction or probability was produced. These simple signals cannot verify a story.</div>}
        </div>
        <div className="panel evidence-panel">
          <div className="panel-heading"><div><h2>Independent evidence</h2><p>Not checked in free mode</p></div><span className={`evidence-status ${evidence.status === 'results' ? 'found' : ''}`}><Globe2 size={14} />{evidence.status === 'results' ? 'Results found' : 'Not run'}</span></div>
          {evidence.items?.length ? <div className="evidence-list">{evidence.items.map((item, index) => <a key={`${item.url}-${index}`} href={item.url} target="_blank" rel="noreferrer"><strong>{item.publisher || 'Fact-check'}</strong><span>{item.claim}</span><small>{item.rating}</small></a>)}</div> : <div className="evidence-empty"><p>{evidence.message || 'No claim verification was performed.'}</p><small>Free mode does not contact external fact-check services. Check the original source independently.</small></div>}
          {source.domain && <div className="source-strip"><span>Article domain</span><strong>{source.domain}</strong><small>{source.reputation_status === 'recognized_reference_domain' ? 'Recognized reference domain · not an endorsement' : 'Source reputation not assessed'}</small></div>}
        </div>
      </section>
      <section className="result-grid lower-grid">
        <div className="panel">
          <div className="panel-heading"><div><h2>Influential terms</h2><p>{hasClassifierPrediction ? 'Contribution scores from the selected model' : 'Free heuristics do not calculate model attribution'}</p></div></div>
          {plotData.length ? <PlotFrame data={plotData} layout={{ height: Math.max(220, explanations.length * 31), margin: { l: 105, r: 18, t: 6, b: 32 }, xaxis: { title: 'Contribution', zeroline: true, zerolinecolor: '#657993', gridcolor: '#1e3148' }, yaxis: { gridcolor: '#1e3148' } }} /> : <EmptyState icon={Activity} title="No word explanation available" text={hasClassifierPrediction ? 'This model or text did not produce interpretable term contributions.' : 'No trained classifier is used in free heuristic mode.'} />}
          {!!Object.keys(finding.word_scores || {}).length && <div className="word-highlight">{highlightWords(result.content || result.headline || '', finding.word_scores)}</div>}
        </div>
        <div className="panel">
          <div className="panel-heading"><div><h2>Content signals</h2><p>Experimental indicators; not truth labels</p></div></div>
          <SignalRow label="Sentiment" value={signals.sentiment?.label || 'Unavailable'} detail={`Lexicon signal · score ${signals.sentiment?.score ?? '—'}`} />
          <SignalRow label="Sensational language" value={signals.sensationalism?.flagged ? 'Detected' : 'Not detected'} detail={signals.sensationalism?.terms?.join(', ') || 'No lexicon matches'} />
          <SignalRow label="Clickbait phrases" value={signals.clickbait?.flagged ? 'Detected' : 'Not detected'} detail={signals.clickbait?.terms?.join(', ') || 'No lexicon matches'} />
          <SignalRow label="Likely topic" value={signals.topic?.label || 'Unclassified'} detail="Keyword-based research signal" />
          <SignalRow label="Similar history item" value={finding.duplicate?.similar ? 'Possible match' : 'No close match'} detail={`${formatPercent(finding.duplicate?.similarity)} overlap · ${finding.duplicate?.scope || 'history unavailable'}`} />
          <div className="heuristic-note">{signals.notice || 'Signals are experimental heuristics and do not determine whether claims are true.'}</div>
        </div>
      </section>
      <section className="panel limitation-panel"><ShieldCheck size={18} /><div><strong>Interpret carefully</strong><p>{finding.limitation || 'Language indicators are not a factual verdict. Read the original article and consult independent sources.'}</p></div>{user && result.id && <button className={`button ${result.saved ? 'saved' : 'secondary'}`} onClick={() => onSave(result, !result.saved)}><Bookmark size={15} />{result.saved ? 'Saved' : 'Save analysis'}</button>}</section>
    </>
  )
}

function highlightWords(text, scores) {
  const tokens = text.split(/(\s+)/)
  return tokens.map((token, index) => {
    const key = token.toLowerCase().replace(/[^a-z]/g, '')
    const score = scores[key]
    if (!score) return <span key={index}>{token}</span>
    return <mark key={index} className={score > 0 ? 'mark-safe' : 'mark-risk'} title={`Model contribution ${score.toFixed(3)}`}>{token}</mark>
  })
}

function SignalRow({ label, value, detail }) {
  return <div className="signal-row"><div><strong>{label}</strong><small>{detail}</small></div><span>{value}</span></div>
}

function Performance({ data, models }) {
  const results = [...(data || [])].filter((item) => Number.isFinite(Number(item.macro_f1)))
  const fields = ['accuracy', 'macro_f1', 'fake_precision', 'fake_recall', 'real_precision', 'real_recall']
  const chart = results.length ? fields.map((metric, index) => ({
    type: 'bar',
    name: metric.replaceAll('_', ' '),
    x: results.map((item) => item.experiment),
    y: results.map((item) => Number(item[metric] || 0)),
    marker: { color: ['#39b7ff', '#617cff', '#1fcaa7', '#ffb454', '#d274ff', '#fb7185'][index] },
  })) : []
  return (
    <>
      <PageHeading eyebrow="RESEARCH BENCHMARKS" title="Model performance" description="Held-out evaluation results for the project experiments. Metrics appear only when trained results are present." />
      <section className="metric-grid performance-stats"><MetricCard label="Trained model files" value={models.length} hint="Present in models/" icon={BarChart3} tone="blue" /><MetricCard label="Evaluated experiments" value={results.length} hint="Test-set results found" icon={Activity} tone="green" /><MetricCard label="Primary metric" value="Macro-F1" hint="Balances both classes" icon={ShieldCheck} tone="purple" /><MetricCard label="Urdu model" value="Not trained" hint="No Urdu dataset/checkpoint found" icon={Globe2} tone="red" /></section>
      <div className="panel performance-chart"><div className="panel-heading"><div><h2>Evaluation metric comparison</h2><p>Each experiment uses the same held-out split when results are available</p></div></div>{chart.length ? <PlotFrame data={chart} layout={{ barmode: 'group', height: 380, yaxis: { range: [0, 1], title: 'Score', gridcolor: '#1e3148' }, legend: { orientation: 'h', y: -0.28 }, margin: { l: 48, r: 18, t: 20, b: 90 } }} /> : <EmptyState icon={BarChart3} title="Evaluation results are not available" text="Add the project dataset and run the training/evaluation pipeline. Synthetic placeholder metrics are not included." />}</div>
      <div className="panel benchmark-table"><div className="panel-heading"><div><h2>Experiment details</h2><p>Precision, recall, F1-score and accuracy per experiment</p></div></div>{results.length ? <div className="table-scroll"><table><thead><tr><th>Experiment</th><th>Model</th><th>Input</th><th>Accuracy</th><th>Macro-F1</th><th>Fake P / R</th><th>Real P / R</th><th>ROC-AUC</th></tr></thead><tbody>{results.map((item) => <tr key={item.experiment}><td><span className="exp-tag">{item.experiment}</span></td><td>{item.model_name}</td><td>{item.setting}</td><td>{formatPercent(item.accuracy)}</td><td>{formatPercent(item.macro_f1)}</td><td>{formatPercent(item.fake_precision)} / {formatPercent(item.fake_recall)}</td><td>{formatPercent(item.real_precision)} / {formatPercent(item.real_recall)}</td><td>{formatPercent(item.roc_auc)}</td></tr>)}</tbody></table></div> : <p className="empty-inline">No real dataset evaluations found. Train models first.</p>}</div>
    </>
  )
}

function History({ user, setLatest, setPage, setNotice }) {
  const [items, setItems] = useState([])
  const [query, setQuery] = useState('')
  const [savedOnly, setSavedOnly] = useState(false)
  const [busy, setBusy] = useState(true)

  const load = useCallback(async () => {
    if (!user) return
    try {
      const params = new URLSearchParams()
      if (query.trim()) params.set('search', query.trim())
      if (savedOnly) params.set('saved_only', 'true')
      const response = await api(`/api/history?${params}`)
      setItems(response.items || [])
    } catch (error) {
      setNotice(error.message)
    } finally {
      setBusy(false)
    }
  }, [query, savedOnly, user, setNotice])

  useEffect(() => { load() }, [load])

  if (!user) return <><PageHeading eyebrow="YOUR WORKSPACE" title="Analysis history" description="Search, reopen, and save your previous analyses." /><div className="panel sign-in-prompt"><Bookmark size={22} /><h2>Sign in to see private history</h2><p>Guest analyses are not stored. Create an account to keep your saved work between sessions.</p></div></>
  return (
    <>
      <PageHeading eyebrow="YOUR WORKSPACE" title="Analysis history" description="Search and revisit saved analyses from your account." action={<button className="button secondary" onClick={() => downloadCsv(items)}><ArrowDownToLine size={15} /> Export CSV</button>} />
      <div className="history-toolbar"><label className="search-field"><Search size={16} /><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search headline or article text" /></label><label className="check-filter"><input type="checkbox" checked={savedOnly} onChange={(event) => setSavedOnly(event.target.checked)} /> Saved only</label></div>
      <div className="panel history-panel">{busy ? <div className="loading-state"><LoaderCircle className="spin" /> Loading history…</div> : items.length ? items.map((item) => { const hasClassifierPrediction = item.probability_real !== null && item.probability_real !== undefined; const flagged = hasClassifierPrediction && item.probability_real < 0.5; return <div className="history-item" key={item.id}><span className={`status-mark ${hasClassifierPrediction ? flagged ? 'risk' : 'safe' : 'neutral'}`}><Activity size={14} /></span><button className="history-open" onClick={() => { setLatest(item); setPage('results') }}><strong>{item.headline || item.content.slice(0, 100)}</strong><small>{new Date(item.created_at).toLocaleString()} · {hasClassifierPrediction ? item.model_id : 'Free heuristic signals'}</small></button><span className="history-score">{formatPercent(item.probability_real)}</span><button className={`icon-button ${item.saved ? 'bookmark-active' : ''}`} aria-label={item.saved ? 'Saved' : 'Not saved'} onClick={async () => { try { await api(`/api/history/${item.id}/saved`, { method: 'PATCH', body: JSON.stringify({ saved: !item.saved }) }); await load() } catch (error) { setNotice(error.message) } }}><Bookmark size={16} /></button></div> }) : <EmptyState icon={Search} title="No matching analyses" text="Try another search or analyze a new article." />}</div>
    </>
  )
}

function downloadCsv(items) {
  const quote = (value) => `"${String(value ?? '').replaceAll('"', '""')}"`
  const rows = [['Date', 'Headline', 'Prediction', 'P(real)', 'Model', 'Saved'], ...items.map((item) => [item.created_at, item.headline, item.prediction, item.probability_real, item.model_id, item.saved])]
  const blob = new Blob([rows.map((row) => row.map(quote).join(',')).join('\n')], { type: 'text/csv;charset=utf-8' })
  const link = document.createElement('a')
  link.href = URL.createObjectURL(blob)
  link.download = 'truthlens-history.csv'
  link.click()
  URL.revokeObjectURL(link.href)
}

function GoogleSignIn({ setUser, setNotice, busy, setBusy }) {
  const [configured, setConfigured] = useState(null)

  useEffect(() => {
    let cancelled = false
    api('/api/auth/google/config')
      .then((config) => {
        if (cancelled) return
        setConfigured(config)
      })
      .catch(() => {
        if (!cancelled) setConfigured({ configured: false, client_id: '' })
      })
    return () => { cancelled = true }
  }, [])

  async function handleCredential(response) {
    setBusy(true)
    setNotice('')
    try {
      const result = await googleLogin(response.credential)
      localStorage.setItem('truthlens-token', result.token)
      setUser(result.user)
      setNotice('Signed in with Google.')
    } catch (error) {
      setNotice(error.message)
    } finally {
      setBusy(false)
    }
  }

  function continueWithGoogle() {
    if (!configured?.configured) {
      setNotice('Google sign-in is not configured. Set GOOGLE_CLIENT_ID on the API server and VITE_GOOGLE_CLIENT_ID in the React app.')
      return
    }
    if (!window.google?.accounts?.id) {
      setNotice('Google Identity Services is still loading. Please try again.')
      return
    }
    window.google.accounts.id.initialize({
      client_id: configured.client_id,
      callback: handleCredential,
    })
    window.google.accounts.id.prompt()
  }

  useEffect(() => {
    if (configured?.configured && !document.querySelector('script[data-truthlens-google]')) {
      const script = document.createElement('script')
      script.src = 'https://accounts.google.com/gsi/client'
      script.async = true
      script.defer = true
      script.dataset.truthlensGoogle = 'true'
      document.head.appendChild(script)
    }
  }, [configured])

  return (
    <div className="google-auth">
      <button className="google-button" type="button" disabled={busy} onClick={continueWithGoogle}>
        <span className="google-logo" aria-hidden="true">G</span>
        {busy ? 'Please wait…' : 'Continue with Google'}
      </button>
      {configured?.configured === false && <small>Google login requires a Google OAuth 2.0 web client ID.</small>}
    </div>
  )
}

function Profile({ user, authMode, setAuthMode, busy, onAuth, onSignOut, setUser, setNotice, setBusy }) {
  const [displayName, setDisplayName] = useState(user?.display_name || '')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [name, setName] = useState('')
  const [saving, setSaving] = useState(false)

  async function updateName(event) {
    event.preventDefault()
    setSaving(true)
    try {
      const updated = await api('/api/profile', { method: 'PATCH', body: JSON.stringify({ display_name: displayName }) })
      setUser(updated)
      setNotice('Profile updated.')
    } catch (error) {
      setNotice(error.message)
    } finally {
      setSaving(false)
    }
  }

  return (
    <>
      <PageHeading eyebrow="ACCOUNT" title="Your profile" description="Manage your account and saved research workspace." />
      {user ? (
        <div className="panel profile-card"><div className="profile-identity"><span className="avatar avatar-large">{user.display_name.slice(0, 1).toUpperCase()}</span><div><h2>{user.display_name}</h2><p>{user.email}</p></div></div><form className="profile-form" onSubmit={updateName}><label className="field-label">Display name<input minLength={2} maxLength={80} required value={displayName} onChange={(event) => setDisplayName(event.target.value)} /></label><button className="button primary" disabled={saving}>{saving ? 'Saving…' : 'Save changes'}</button></form><button className="button danger-outline" onClick={onSignOut}><LogOut size={15} /> Sign out</button></div>
      ) : (
        <div className="panel auth-card">
          <div className="auth-tabs">
            <button className={authMode === 'login' ? 'selected' : ''} onClick={() => setAuthMode('login')}>Sign in</button>
            <button className={authMode === 'register' ? 'selected' : ''} onClick={() => setAuthMode('register')}>Create account</button>
          </div>
          <p className="auth-intro">{authMode === 'login' ? 'Sign in to search, revisit, and save your own analysis history.' : 'Create a private workspace for your analysis history.'}</p>
          <GoogleSignIn setUser={setUser} setNotice={setNotice} busy={busy} setBusy={setBusy} />
          <div className="auth-divider"><span>or continue with email</span></div>
          <form className="auth-form" onSubmit={(event) => { event.preventDefault(); onAuth({ email, password, displayName: name }) }}>
            {authMode === 'register' && <label className="field-label">Display name<input required minLength={2} maxLength={80} value={name} onChange={(event) => setName(event.target.value)} placeholder="Your name" /></label>}
            <label className="field-label">Email<input required type="email" autoComplete="email" value={email} onChange={(event) => setEmail(event.target.value)} placeholder="you@example.com" /></label>
            <label className="field-label">Password<input required type="password" minLength={authMode === 'register' ? 8 : 1} autoComplete={authMode === 'login' ? 'current-password' : 'new-password'} value={password} onChange={(event) => setPassword(event.target.value)} placeholder={authMode === 'register' ? 'At least 8 characters' : 'Your password'} /></label>
            <button className="button primary button-large" disabled={busy}>{busy ? <LoaderCircle className="spin" size={17} /> : <LogIn size={16} />}{busy ? 'Please wait…' : authMode === 'login' ? 'Sign in' : 'Create account'}</button>
          </form>
          <p className="auth-security">Passwords are stored as salted PBKDF2 hashes. Use HTTPS when deploying outside your local machine.</p>
        </div>
      )}
    </>
  )
}

export default App
