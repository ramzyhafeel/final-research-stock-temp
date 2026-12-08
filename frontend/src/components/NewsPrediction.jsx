import React, { useState, useEffect } from 'react';
import { 
  BarChart, Bar, Cell, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid,
  PieChart, Pie, AreaChart, Area, ReferenceLine
} from 'recharts';
import { 
  BrainCircuit, Sparkles, TrendingUp, TrendingDown, AlertTriangle, ShieldAlert,
  Vote, HelpCircle, Layers, CheckCircle2, Sliders, RefreshCw, Send, ArrowRight
} from 'lucide-react';
import { fetchTopStocks, fetchNews, fetchEvents, predictStockReaction } from '../api';

export default function NewsPrediction() {
  const [stocks, setStocks] = useState([]);
  const [selectedStock, setSelectedStock] = useState('COMB.N0000');
  const [horizon, setHorizon] = useState(1);
  const [inputMode, setInputMode] = useState('LIVE'); // LIVE, HISTORICAL, SIMULATION

  // News & Events source lists
  const [liveArticles, setLiveArticles] = useState([]);
  const [historicalEvents, setHistoricalEvents] = useState([]);
  const [selectedArticle, setSelectedArticle] = useState(null);

  // Custom simulation state
  const [simHeadline, setSimHeadline] = useState('Central Bank of Sri Lanka announces unexpected policy rate adjustment to stimulate private credit growth');
  const [simCategory, setSimCategory] = useState('GOVERNMENT_POLICY');
  const [simSentiment, setSimSentiment] = useState(0.25);

  // Prediction output
  const [predictionResult, setPredictionResult] = useState(null);
  const [loadingPred, setLoadingPred] = useState(false);
  const [error, setError] = useState(null);

  // Initial load
  useEffect(() => {
    fetchTopStocks().then(res => setStocks(res.stocks || []));
    fetchNews('ALL', 30).then(res => {
      setLiveArticles(res.articles || []);
      if (res.articles && res.articles.length > 0) {
        setSelectedArticle(res.articles[0]);
      }
    });
    fetchEvents('ALL').then(res => setHistoricalEvents(res.events || []));
  }, []);

  const handleRunPrediction = async () => {
    setLoadingPred(true);
    setError(null);

    let articlePayload = null;
    if (inputMode === 'LIVE') {
      articlePayload = selectedArticle;
    } else if (inputMode === 'HISTORICAL') {
      if (selectedArticle) {
        articlePayload = {
          headline: selectedArticle.title || selectedArticle.headline,
          category: selectedArticle.event_category || selectedArticle.category,
          source_name: selectedArticle.source_name,
          published_date: selectedArticle.event_date || selectedArticle.published_date,
          sentiment_score: 0.1
        };
      }
    } else {
      // SIMULATION
      articlePayload = {
        headline: simHeadline,
        category: simCategory,
        source_name: 'Policy Simulation Engine',
        published_date: new Date().toISOString().slice(0, 10),
        sentiment_score: parseFloat(simSentiment)
      };
    }

    if (!articlePayload) {
      setError('Please select or specify an article first.');
      setLoadingPred(false);
      return;
    }

    try {
      const res = await predictStockReaction({
        article: articlePayload,
        stock_symbol: selectedStock,
        horizon: parseInt(horizon)
      });
      setPredictionResult(res);
      setLoadingPred(false);
    } catch (err) {
      console.error(err);
      setError(err.message || 'Prediction execution failed.');
      setLoadingPred(false);
    }
  };

  // Format SHAP features for horizontal bar chart
  const shapData = predictionResult?.shap_contributions ? 
    Object.entries(predictionResult.shap_contributions).map(([k, v]) => ({
      feature: k.replace(/_/g, ' '),
      impact: Number(v),
      color: Number(v) >= 0 ? '#10b981' : '#f43f5e'
    })).sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact)).slice(0, 8)
    : [];

  // Direction donut data
  const probUp = predictionResult?.direction_probabilities?.UP != null 
    ? (predictionResult.direction_probabilities.UP > 1 ? predictionResult.direction_probabilities.UP : predictionResult.direction_probabilities.UP * 100)
    : 65;
  const probDown = predictionResult?.direction_probabilities?.DOWN != null 
    ? (predictionResult.direction_probabilities.DOWN > 1 ? predictionResult.direction_probabilities.DOWN : predictionResult.direction_probabilities.DOWN * 100)
    : 35;

  const probData = predictionResult ? [
    { name: 'Upward (Bullish)', value: Math.round(probUp), color: '#10b981' },
    { name: 'Downward (Bearish)', value: Math.round(probDown), color: '#f43f5e' }
  ] : [];

  // Price Trajectory Fan data (Smooth 3-point progression)
  const trajectoryData = [];
  if (predictionResult) {
    const p0 = predictionResult.current_price || 100.0;
    const pTarget = predictionResult.predicted_price || p0;
    const lower = predictionResult.confidence_interval_95?.[0] || pTarget * 0.98;
    const upper = predictionResult.confidence_interval_95?.[1] || pTarget * 1.02;

    trajectoryData.push({
      session: 'T-0 (Base)',
      price: Number(p0.toFixed(2)),
      lower: Number(p0.toFixed(2)),
      upper: Number(p0.toFixed(2))
    });

    if (horizon > 1) {
      const midStep = Math.round(horizon / 2);
      const midP = p0 + (pTarget - p0) * 0.52;
      const midLower = p0 + (lower - p0) * 0.52;
      const midUpper = p0 + (upper - p0) * 0.52;
      trajectoryData.push({
        session: `T+${midStep} (Mid)`,
        price: Number(midP.toFixed(2)),
        lower: Number(midLower.toFixed(2)),
        upper: Number(midUpper.toFixed(2))
      });
    }

    trajectoryData.push({
      session: `T+${horizon} (Est)`,
      price: Number(pTarget.toFixed(2)),
      lower: Number(lower.toFixed(2)),
      upper: Number(upper.toFixed(2))
    });
  }

  return (
    <div style={{ padding: '24px', maxWidth: '1440px', margin: '0 auto', display: 'flex', flexDirection: 'column', gap: '24px' }}>
      
      {/* Title Card */}
      <div className="glass-card" style={{ padding: '20px', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div>
          <h2 style={{ fontSize: '18px', fontWeight: 800, color: '#ffffff', display: 'flex', alignItems: 'center', gap: '10px' }}>
            <BrainCircuit size={22} color="#00f0ff" />
            Machine Learning News-Driven Stock Reaction Predictor
          </h2>
          <p style={{ fontSize: '12px', color: 'var(--text-muted)', marginTop: '4px' }}>
            Conditional expectation model trained on 2000–2025 Sri Lankan political shocks and market microstructure
          </p>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span className="badge badge-neutral mono">XGBOOST REGRESSOR + CLASSIFIER</span>
          <span className="badge badge-neutral mono">SHAP EXPLAINABILITY</span>
        </div>
      </div>

      {/* Main Interactive Workbench: Left Configuration, Right Prediction Display */}
      <div style={{ display: 'grid', gridTemplateColumns: '1.2fr 1.8fr', gap: '20px' }}>
        
        {/* Left Control Column */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
          
          {/* Mode Switcher */}
          <div className="glass-card" style={{ padding: '16px' }}>
            <p style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-dim)', marginBottom: '8px' }}>
              STEP 1: SELECT INPUT SOURCE
            </p>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '6px' }}>
              {[
                { id: 'LIVE', label: 'Live RSS' },
                { id: 'HISTORICAL', label: 'Replay Archive' },
                { id: 'SIMULATION', label: 'Simulator' },
              ].map(m => (
                <button
                  key={m.id}
                  onClick={() => {
                    setInputMode(m.id);
                    if (m.id === 'HISTORICAL' && historicalEvents.length > 0) {
                      setSelectedArticle(historicalEvents[0]);
                    } else if (m.id === 'LIVE' && liveArticles.length > 0) {
                      setSelectedArticle(liveArticles[0]);
                    }
                  }}
                  style={{
                    padding: '8px 4px',
                    borderRadius: '6px',
                    fontSize: '11px',
                    fontWeight: 600,
                    cursor: 'pointer',
                    background: inputMode === m.id ? '#0284c7' : 'var(--bg-secondary)',
                    color: inputMode === m.id ? '#ffffff' : 'var(--text-muted)',
                    border: inputMode === m.id ? '1px solid #38bdf8' : '1px solid var(--border-color)',
                    transition: 'all 0.15s ease'
                  }}
                >
                  {m.label}
                </button>
              ))}
            </div>

            {/* Input Form based on Mode */}
            <div style={{ marginTop: '16px' }}>
              {inputMode === 'LIVE' && (
                <div>
                  <label style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Choose Live Scraped News Article:</label>
                  <select
                    style={{
                      width: '100%',
                      padding: '8px',
                      marginTop: '6px',
                      background: 'var(--bg-secondary)',
                      border: '1px solid var(--border-color)',
                      borderRadius: '8px',
                      color: '#ffffff',
                      fontSize: '12px'
                    }}
                    value={selectedArticle?.article_id || ''}
                    onChange={e => {
                      const art = liveArticles.find(a => a.article_id === e.target.value);
                      setSelectedArticle(art);
                    }}
                  >
                    {liveArticles.map((a, i) => (
                      <option key={i} value={a.article_id}>
                        [{a.category ? a.category.slice(0, 10) : 'NEWS'}] {a.headline ? a.headline.slice(0, 45) : 'Headline'}...
                      </option>
                    ))}
                  </select>
                </div>
              )}

              {inputMode === 'HISTORICAL' && (
                <div>
                  <label style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Choose Historical Verified Event (2000–2025):</label>
                  <select
                    style={{
                      width: '100%',
                      padding: '8px',
                      marginTop: '6px',
                      background: 'var(--bg-secondary)',
                      border: '1px solid var(--border-color)',
                      borderRadius: '8px',
                      color: '#ffffff',
                      fontSize: '12px'
                    }}
                    value={selectedArticle?.event_id || ''}
                    onChange={e => {
                      const ev = historicalEvents.find(a => a.event_id === e.target.value);
                      setSelectedArticle(ev);
                    }}
                  >
                    {historicalEvents.map((ev, i) => (
                      <option key={i} value={ev.event_id}>
                        [{ev.event_date}] {ev.event_category?.slice(0, 8)}: {ev.event_title?.slice(0, 42)}...
                      </option>
                    ))}
                  </select>
                </div>
              )}

              {inputMode === 'SIMULATION' && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                  <div>
                    <label style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Custom Political News Headline:</label>
                    <textarea
                      rows={3}
                      value={simHeadline}
                      onChange={e => setSimHeadline(e.target.value)}
                      style={{
                        width: '100%',
                        padding: '8px',
                        marginTop: '4px',
                        background: 'var(--bg-secondary)',
                        border: '1px solid var(--border-color)',
                        borderRadius: '8px',
                        color: '#ffffff',
                        fontSize: '12px'
                      }}
                    />
                  </div>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px' }}>
                    <div>
                      <label style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Category:</label>
                      <select
                        value={simCategory}
                        onChange={e => setSimCategory(e.target.value)}
                        style={{
                          width: '100%',
                          padding: '6px',
                          marginTop: '4px',
                          background: 'var(--bg-secondary)',
                          border: '1px solid var(--border-color)',
                          borderRadius: '8px',
                          color: '#ffffff',
                          fontSize: '11px'
                        }}
                      >
                        <option value="GOVERNMENT_POLICY">Government Policy</option>
                        <option value="POLITICAL_ARREST">Political Arrest</option>
                        <option value="ELECTION">Election / Vote</option>
                      </select>
                    </div>
                    <div>
                      <label style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Sentiment Score ({simSentiment}):</label>
                      <input 
                        type="range" 
                        min="-1" 
                        max="1" 
                        step="0.05" 
                        value={simSentiment} 
                        onChange={e => setSimSentiment(e.target.value)}
                        style={{ width: '100%', marginTop: '8px' }}
                      />
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Target Stock and Horizon Selection */}
          <div className="glass-card" style={{ padding: '16px' }}>
            <p style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-dim)', marginBottom: '8px' }}>
              STEP 2: TARGET STOCK & PREDICTION HORIZON
            </p>

            <div style={{ marginBottom: '12px' }}>
              <label style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Select Target Equity:</label>
              <select
                value={selectedStock}
                onChange={e => setSelectedStock(e.target.value)}
                style={{
                  width: '100%',
                  padding: '8px',
                  marginTop: '4px',
                  background: 'var(--bg-secondary)',
                  border: '1px solid var(--border-color)',
                  borderRadius: '8px',
                  color: '#ffffff',
                  fontSize: '13px',
                  fontWeight: 600
                }}
              >
                {stocks.map(s => (
                  <option key={s.stock_symbol} value={s.stock_symbol}>
                    {s.stock_symbol} — {s.company_name.slice(0, 24)} (Rs. {s.latest_price})
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Forecast Horizon:</label>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '8px', marginTop: '6px' }}>
                {[
                  { h: 1, label: '1 Trading Day' },
                  { h: 5, label: '5 Days (1 Wk)' },
                  { h: 21, label: '21 Days (1 Mo)' }
                ].map(opt => (
                  <button
                    key={opt.h}
                    onClick={() => setHorizon(opt.h)}
                    style={{
                      padding: '8px 4px',
                      borderRadius: '6px',
                      fontSize: '11px',
                      fontWeight: 600,
                      cursor: 'pointer',
                      background: horizon === opt.h ? '#00f0ff' : 'var(--bg-secondary)',
                      color: horizon === opt.h ? '#070c18' : 'var(--text-muted)',
                      border: horizon === opt.h ? '1px solid #00f0ff' : '1px solid var(--border-color)',
                      transition: 'all 0.15s ease'
                    }}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <button
              onClick={handleRunPrediction}
              disabled={loadingPred}
              className="btn-primary"
              style={{
                width: '100%',
                marginTop: '18px',
                padding: '12px',
                justifyContent: 'center',
                fontSize: '14px',
                fontWeight: 700
              }}
            >
              {loadingPred ? (
                <>
                  <RefreshCw size={16} className="spin-anim" />
                  <span>Computing Multi-Feature Prediction...</span>
                </>
              ) : (
                <>
                  <Sparkles size={16} />
                  <span>Execute ML Prediction</span>
                </>
              )}
            </button>

            {error && (
              <p style={{ fontSize: '12px', color: '#f43f5e', marginTop: '8px' }}>{error}</p>
            )}
          </div>

        </div>

        {/* Right Output Column: Forecast Results & Visuals */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
          
          {predictionResult ? (
            <>
              {/* Primary Prediction KPI Card */}
              <div className="glass-card" style={{ padding: '20px', border: '1px solid #00f0ff', background: 'rgba(18, 28, 51, 0.95)' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <div>
                    <span className="badge" style={{ background: 'rgba(0, 240, 255, 0.1)', color: '#00f0ff' }}>
                      QUANTITATIVE FORECAST (T+{predictionResult.horizon} HORIZON)
                    </span>
                    <h3 style={{ fontSize: '18px', fontWeight: 800, color: '#ffffff', marginTop: '6px' }}>
                      {predictionResult.stock_symbol} ({predictionResult.company_name})
                    </h3>
                  </div>

                  <div style={{ textAlign: 'right' }}>
                    <p style={{ fontSize: '10px', color: 'var(--text-dim)' }}>DIRECTION CALL</p>
                    <span className="badge" style={{ 
                      fontSize: '13px', 
                      padding: '4px 10px',
                      background: predictionResult.predicted_direction === 'UP' ? 'rgba(16, 185, 129, 0.2)' : 'rgba(244, 63, 94, 0.2)',
                      color: predictionResult.predicted_direction === 'UP' ? '#10b981' : '#f43f5e',
                      border: `1px solid ${predictionResult.predicted_direction === 'UP' ? '#10b981' : '#f43f5e'}`
                    }}>
                      {predictionResult.predicted_direction}WARD ({predictionResult.direction_confidence_pct}%)
                    </span>
                  </div>
                </div>

                {/* 3 Metric Tiles: Baseline, Expected Return, Estimated Target */}
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '12px', marginTop: '16px' }}>
                  <div style={{ background: 'var(--bg-secondary)', padding: '12px', borderRadius: '8px' }}>
                    <p style={{ fontSize: '10px', color: 'var(--text-dim)' }}>BASELINE PRICE</p>
                    <p className="mono" style={{ fontSize: '18px', fontWeight: 800, color: '#ffffff', marginTop: '2px' }}>
                      Rs. {predictionResult.current_price?.toFixed(2)}
                    </p>
                  </div>

                  <div style={{ background: 'var(--bg-secondary)', padding: '12px', borderRadius: '8px' }}>
                    <p style={{ fontSize: '10px', color: 'var(--text-dim)' }}>PREDICTED RETURN</p>
                    <p className="mono" style={{ 
                      fontSize: '18px', 
                      fontWeight: 800, 
                      color: predictionResult.predicted_return_pct >= 0 ? '#10b981' : '#f43f5e', 
                      marginTop: '2px' 
                    }}>
                      {predictionResult.predicted_return_pct >= 0 ? `+${predictionResult.predicted_return_pct}%` : `${predictionResult.predicted_return_pct}%`}
                    </p>
                  </div>

                  <div style={{ background: 'var(--bg-secondary)', padding: '12px', borderRadius: '8px' }}>
                    <p style={{ fontSize: '10px', color: 'var(--text-dim)' }}>ESTIMATED TARGET PRICE</p>
                    <p className="mono" style={{ fontSize: '18px', fontWeight: 800, color: '#00f0ff', marginTop: '2px' }}>
                      Rs. {predictionResult.predicted_price?.toFixed(2)}
                    </p>
                  </div>
                </div>

                <div style={{ marginTop: '12px', fontSize: '11px', color: 'var(--text-muted)', display: 'flex', justifyContent: 'space-between' }}>
                  <span>95% Confidence Interval: <strong style={{ color: '#ffffff' }}>Rs. {predictionResult.confidence_interval_95?.[0]?.toFixed(2)} — Rs. {predictionResult.confidence_interval_95?.[1]?.toFixed(2)}</strong></span>
                  <span>Uncertainty Margin: <strong style={{ color: '#f59e0b' }}>±{predictionResult.uncertainty_pct}%</strong></span>
                </div>
              </div>

              {/* Two Visual Cards: Trajectory Fan & Direction Donut */}
              <div style={{ display: 'grid', gridTemplateColumns: '1.4fr 1fr', gap: '16px' }}>
                
                {/* Price Trajectory Fan Area Chart */}
                <div className="glass-card" style={{ padding: '16px' }}>
                  <h4 style={{ fontSize: '13px', fontWeight: 700, color: '#ffffff', marginBottom: '8px' }}>
                    Expected Trajectory & 95% Confidence Band
                  </h4>
                  <div style={{ height: '180px', width: '100%' }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={trajectoryData} margin={{ top: 10, right: 10, left: -10, bottom: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e2c4d" vertical={false} />
                        <XAxis dataKey="session" stroke="#64748b" fontSize={10} tickLine={false} />
                        <YAxis domain={['auto', 'auto']} stroke="#64748b" fontSize={10} tickLine={false} tickFormatter={v => `Rs.${v.toFixed(0)}`} />
                        <Tooltip 
                          content={({ active, payload }) => {
                            if (active && payload && payload.length) {
                              const d = payload[0].payload;
                              return (
                                <div className="custom-tooltip">
                                  <p style={{ fontSize: '10px', color: 'var(--text-muted)' }}>{d.session}</p>
                                  <p className="mono" style={{ fontSize: '12px', color: '#00f0ff' }}>Expected: Rs. {d.price.toFixed(2)}</p>
                                  <p className="mono" style={{ fontSize: '10px', color: 'var(--text-dim)' }}>95% CI: Rs. {d.lower.toFixed(2)} - Rs. {d.upper.toFixed(2)}</p>
                                </div>
                              );
                            }
                            return null;
                          }}
                        />
                        <Area type="monotone" dataKey="upper" stroke="#38bdf8" fill="#38bdf8" fillOpacity={0.15} strokeDasharray="3 3" />
                        <Area type="monotone" dataKey="price" stroke="#00f0ff" strokeWidth={2} fillOpacity={0} />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                {/* Direction Probability Donut */}
                <div className="glass-card" style={{ padding: '16px', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
                  <h4 style={{ fontSize: '13px', fontWeight: 700, color: '#ffffff', alignSelf: 'flex-start' }}>
                    Directional Probabilities
                  </h4>
                  <div style={{ height: '140px', width: '100%' }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <PieChart>
                        <Pie
                          data={probData}
                          cx="50%"
                          cy="50%"
                          innerRadius={36}
                          outerRadius={55}
                          paddingAngle={4}
                          dataKey="value"
                        >
                          {probData.map((e, idx) => (
                            <Cell key={`cell-${idx}`} fill={e.color} />
                          ))}
                        </Pie>
                        <Tooltip 
                          content={({ active, payload }) => {
                            if (active && payload && payload.length) {
                              return (
                                <div className="custom-tooltip" style={{ padding: '4px 8px' }}>
                                  <p style={{ fontSize: '11px', color: payload[0].payload.color }}>
                                    {payload[0].name}: {payload[0].value}%
                                  </p>
                                </div>
                              );
                            }
                            return null;
                          }}
                        />
                      </PieChart>
                    </ResponsiveContainer>
                  </div>
                  <div style={{ display: 'flex', gap: '14px', fontSize: '11px', marginTop: '4px' }}>
                    <span style={{ color: '#10b981', fontWeight: 600 }}>Up: {probData[0]?.value}%</span>
                    <span style={{ color: '#f43f5e', fontWeight: 600 }}>Down: {probData[1]?.value}%</span>
                  </div>
                </div>

              </div>

              {/* SHAP Feature Waterfall / Horizontal Bar Chart */}
              <div className="glass-card" style={{ padding: '18px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px' }}>
                  <h4 style={{ fontSize: '14px', fontWeight: 700, color: '#ffffff' }}>
                    SHAP Local Feature Attribution
                  </h4>
                  <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                    Marginal % Impact on Return
                  </span>
                </div>

                <div style={{ height: '220px', width: '100%' }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart layout="vertical" data={shapData} margin={{ top: 5, right: 30, left: 70, bottom: 5 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e2c4d" horizontal={false} />
                      <XAxis type="number" stroke="#64748b" fontSize={10} tickFormatter={v => `${v > 0 ? '+' : ''}${v.toFixed(2)}%`} />
                      <YAxis type="category" dataKey="feature" stroke="#94a3b8" fontSize={10} tickLine={false} width={100} />
                      <Tooltip 
                        content={({ active, payload }) => {
                          if (active && payload && payload.length) {
                            const d = payload[0].payload;
                            return (
                              <div className="custom-tooltip">
                                <p style={{ fontSize: '11px', fontWeight: 600, color: '#ffffff' }}>{d.feature}</p>
                                <p className="mono" style={{ fontSize: '12px', color: d.color }}>
                                  Contribution: {d.impact > 0 ? `+${d.impact.toFixed(3)}%` : `${d.impact.toFixed(3)}%`}
                                </p>
                              </div>
                            );
                          }
                          return null;
                        }}
                      />
                      <ReferenceLine x={0} stroke="#475569" />
                      <Bar dataKey="impact" radius={[0, 4, 4, 0]}>
                        {shapData.map((entry, index) => (
                          <Cell key={`cell-${index}`} fill={entry.color} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Nearest Neighbor Historical Analogous Events */}
              {predictionResult.similar_historical_events && predictionResult.similar_historical_events.length > 0 && (
                <div className="glass-card" style={{ padding: '18px' }}>
                  <h4 style={{ fontSize: '14px', fontWeight: 700, color: '#ffffff', marginBottom: '10px' }}>
                    Historical Precedents & Analogous Shocks (2000–2025)
                  </h4>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                    {predictionResult.similar_historical_events.map((sim, idx) => (
                      <div 
                        key={idx}
                        style={{
                          padding: '10px 14px',
                          borderRadius: '8px',
                          background: 'var(--bg-secondary)',
                          border: '1px solid var(--border-color)',
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center'
                        }}
                      >
                        <div style={{ flex: 1, paddingRight: '16px' }}>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                            <span className="mono" style={{ fontSize: '11px', color: '#00f0ff' }}>{sim.event_date}</span>
                            <span className="badge badge-neutral" style={{ fontSize: '9px' }}>{sim.category}</span>
                            <span style={{ fontSize: '10px', color: 'var(--text-dim)' }}>Similarity: {sim.similarity_score}%</span>
                          </div>
                          <p style={{ fontSize: '12px', color: '#ffffff', fontWeight: 600, marginTop: '3px' }}>
                            {sim.title}
                          </p>
                        </div>
                        <div style={{ textAlign: 'right' }}>
                          <p style={{ fontSize: '10px', color: 'var(--text-dim)' }}>ACTUAL RETURN</p>
                          <span className="mono" style={{ 
                            fontSize: '13px', 
                            fontWeight: 700, 
                            color: (sim.actual_stock_return_pct || 0) >= 0 ? '#10b981' : '#f43f5e' 
                          }}>
                            {(sim.actual_stock_return_pct || 0) >= 0 ? `+${sim.actual_stock_return_pct}%` : `${sim.actual_stock_return_pct}%`}
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

            </>
          ) : (
            <div className="glass-card" style={{ padding: '60px', textAlign: 'center', color: 'var(--text-muted)' }}>
              <BrainCircuit size={48} color="#334155" style={{ margin: '0 auto 16px auto', display: 'block' }} />
              <h3 style={{ fontSize: '16px', color: '#ffffff', fontWeight: 700 }}>Awaiting Prediction Execution</h3>
              <p style={{ fontSize: '13px', maxWidth: '400px', margin: '8px auto 0 auto', lineHeight: 1.5 }}>
                Select an input news article or simulation headline, choose an equity from the 20 sensitive stocks, and click <strong>"Execute ML Prediction"</strong> to generate the forecast, SHAP breakdown, and confidence fan.
              </p>
            </div>
          )}

        </div>

      </div>

    </div>
  );
}
