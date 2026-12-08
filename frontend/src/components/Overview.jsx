import React, { useState, useEffect } from 'react';
import { 
  AreaChart, Area, XAxis, YAxis, Tooltip, ResponsiveContainer, 
  BarChart, Bar, PieChart, Pie, Cell, CartesianGrid, Legend 
} from 'recharts';
import { 
  Database, FileCheck, Award, Zap, TrendingUp, AlertTriangle, 
  ShieldAlert, Vote, ArrowUpRight, ArrowDownRight, Layers
} from 'lucide-react';
import { fetchOverview } from '../api';

const CATEGORY_COLORS = {
  GOVERNMENT_POLICY: '#f59e0b',
  POLITICAL_ARREST: '#f43f5e',
  ELECTION: '#3b82f6',
};

export default function Overview({ onSelectStock }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetchOverview()
      .then(d => {
        setData(d);
        setLoading(false);
      })
      .catch(err => {
        console.error(err);
        setError(err.message);
        setLoading(false);
      });
  }, []);

  if (loading) {
    return (
      <div style={{ padding: '60px', textAlign: 'center', color: 'var(--text-muted)' }}>
        <div style={{ display: 'inline-block', width: '32px', height: '32px', border: '3px solid #00f0ff', borderTopColor: 'transparent', borderRadius: '50%', animation: 'spin 1s linear infinite' }} />
        <p style={{ marginTop: '16px' }}>Loading Colombo Stock Exchange Research Overview...</p>
      </div>
    );
  }

  if (error || !data) {
    return (
      <div style={{ padding: '40px', textAlign: 'center', color: '#f43f5e' }}>
        <p>Error loading overview: {error || 'Unable to connect to backend'}</p>
        <p style={{ fontSize: '12px', color: 'var(--text-muted)', marginTop: '8px' }}>Ensure FastAPI backend is running on http://127.0.0.1:8000</p>
      </div>
    );
  }

  const { market, dataset_stats, aspi_trend, sector_summary, recent_news, recent_predictions } = data;

  // Event Category Pie Data
  const categoryData = [
    { name: 'Government Policy', value: dataset_stats.policy_events, color: '#f59e0b' },
    { name: 'Political Arrests', value: dataset_stats.arrest_events, color: '#f43f5e' },
    { name: 'Elections', value: dataset_stats.election_events, color: '#3b82f6' },
  ];

  return (
    <div style={{ padding: '24px', maxWidth: '1440px', margin: '0 auto', display: 'flex', flexDirection: 'column', gap: '24px' }}>
      
      {/* Top Research Metrics Row */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '16px' }}>
        
        <div className="glass-card" style={{ padding: '18px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', color: 'var(--text-muted)' }}>
            <span style={{ fontSize: '12px', fontWeight: 600 }}>HISTORICAL STOCK RECORDS</span>
            <Database size={18} color="#00f0ff" />
          </div>
          <div style={{ marginTop: '10px', display: 'flex', alignItems: 'baseline', gap: '8px' }}>
            <span className="mono" style={{ fontSize: '26px', fontWeight: 800, color: '#ffffff' }}>
              {dataset_stats.total_stock_records.toLocaleString()}
            </span>
          </div>
          <p style={{ fontSize: '11px', color: 'var(--text-dim)', marginTop: '4px' }}>
            693 securities • 2001–2025 daily series
          </p>
        </div>

        <div className="glass-card" style={{ padding: '18px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', color: 'var(--text-muted)' }}>
            <span style={{ fontSize: '12px', fontWeight: 600 }}>VERIFIED POLITICAL EVENTS</span>
            <Award size={18} color="#f59e0b" />
          </div>
          <div style={{ marginTop: '10px', display: 'flex', alignItems: 'baseline', gap: '8px' }}>
            <span className="mono" style={{ fontSize: '26px', fontWeight: 800, color: '#f59e0b' }}>
              {dataset_stats.total_political_events}
            </span>
            <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Verified Events</span>
          </div>
          <p style={{ fontSize: '11px', color: 'var(--text-dim)', marginTop: '4px' }}>
            66 Policy • 34 Arrests • 41 Elections
          </p>
        </div>

        <div className="glass-card" style={{ padding: '18px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', color: 'var(--text-muted)' }}>
            <span style={{ fontSize: '12px', fontWeight: 600 }}>EVENT STUDY OBSERVATIONS</span>
            <FileCheck size={18} color="#10b981" />
          </div>
          <div style={{ marginTop: '10px', display: 'flex', alignItems: 'baseline', gap: '8px' }}>
            <span className="mono" style={{ fontSize: '26px', fontWeight: 800, color: '#10b981' }}>
              {dataset_stats.event_impact_observations.toLocaleString()}
            </span>
          </div>
          <p style={{ fontSize: '11px', color: 'var(--text-dim)', marginTop: '4px' }}>
            Estimation Window [-120, -21] • Event [0, 5]
          </p>
        </div>

        <div className="glass-card" style={{ padding: '18px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', color: 'var(--text-muted)' }}>
            <span style={{ fontSize: '12px', fontWeight: 600 }}>SENSITIVE EQUITIES</span>
            <Zap size={18} color="#3b82f6" />
          </div>
          <div style={{ marginTop: '10px', display: 'flex', alignItems: 'baseline', gap: '8px' }}>
            <span className="mono" style={{ fontSize: '26px', fontWeight: 800, color: '#3b82f6' }}>
              {dataset_stats.selected_stocks_count}
            </span>
            <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Equities Modeled</span>
          </div>
          <p style={{ fontSize: '11px', color: 'var(--text-dim)', marginTop: '4px' }}>
            Banking, Capital Goods, Food & Beverage
          </p>
        </div>

      </div>

      {/* Main Charts Row: ASPI Trend Area Chart + Event Distribution Pie */}
      <div style={{ display: 'grid', gridTemplateColumns: '2fr 1fr', gap: '20px' }}>
        
        {/* ASPI Interactive 120-Day Trend */}
        <div className="glass-card" style={{ padding: '20px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px' }}>
            <div>
              <h2 style={{ fontSize: '15px', fontWeight: 700, color: '#ffffff', display: 'flex', alignItems: 'center', gap: '8px' }}>
                <TrendingUp size={18} color="#00f0ff" />
                All Share Price Index (ASPI) — Recent 120 Trading Sessions
              </h2>
              <p style={{ fontSize: '12px', color: 'var(--text-muted)', marginTop: '2px' }}>
                Benchmark Sri Lankan equity market trajectory and daily return fluctuations
              </p>
            </div>
            <span className="badge badge-neutral mono">CSE BENCHMARK</span>
          </div>

          <div style={{ height: '280px', width: '100%' }}>
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={aspi_trend} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
                <defs>
                  <linearGradient id="aspiGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#00f0ff" stopOpacity={0.35}/>
                    <stop offset="95%" stopColor="#00f0ff" stopOpacity={0.0}/>
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e2c4d" vertical={false} />
                <XAxis 
                  dataKey="date" 
                  stroke="#64748b" 
                  fontSize={11} 
                  tickLine={false} 
                  tickFormatter={(val) => val ? val.slice(5) : ''}
                />
                <YAxis 
                  stroke="#64748b" 
                  fontSize={11} 
                  tickLine={false} 
                  domain={['auto', 'auto']}
                  tickFormatter={(v) => Number(v).toLocaleString()}
                />
                <Tooltip 
                  content={({ active, payload, label }) => {
                    if (active && payload && payload.length) {
                      const item = payload[0].payload;
                      return (
                        <div className="custom-tooltip">
                          <p style={{ fontSize: '11px', color: 'var(--text-muted)' }}>{label}</p>
                          <p className="mono" style={{ fontSize: '14px', fontWeight: 700, color: '#00f0ff', marginTop: '4px' }}>
                            ASPI: {item.aspi.toLocaleString(undefined, { minimumFractionDigits: 2 })}
                          </p>
                          <p className="mono" style={{ fontSize: '12px', color: item.return_pct >= 0 ? '#10b981' : '#f43f5e', marginTop: '2px' }}>
                            Daily Return: {item.return_pct >= 0 ? `+${item.return_pct}%` : `${item.return_pct}%`}
                          </p>
                        </div>
                      );
                    }
                    return null;
                  }}
                />
                <Area type="monotone" dataKey="aspi" stroke="#00f0ff" strokeWidth={2} fillOpacity={1} fill="url(#aspiGrad)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Political Event Categories Pie */}
        <div className="glass-card" style={{ padding: '20px', display: 'flex', flexDirection: 'column' }}>
          <div style={{ marginBottom: '12px' }}>
            <h2 style={{ fontSize: '15px', fontWeight: 700, color: '#ffffff', display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Layers size={18} color="#f59e0b" />
              Event Breakdown (141 Total)
            </h2>
            <p style={{ fontSize: '12px', color: 'var(--text-muted)', marginTop: '2px' }}>
              Three targeted political research domains
            </p>
          </div>

          <div style={{ height: '190px', width: '100%', position: 'relative' }}>
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={categoryData}
                  cx="50%"
                  cy="50%"
                  innerRadius={50}
                  outerRadius={80}
                  paddingAngle={4}
                  dataKey="value"
                >
                  {categoryData.map((entry, index) => (
                    <Cell key={`cell-${index}`} fill={entry.color} stroke="#0d1527" strokeWidth={2} />
                  ))}
                </Pie>
                <Tooltip 
                  content={({ active, payload }) => {
                    if (active && payload && payload.length) {
                      const item = payload[0].payload;
                      const pct = Math.round((item.value / dataset_stats.total_political_events) * 100);
                      return (
                        <div className="custom-tooltip">
                          <p style={{ fontSize: '12px', fontWeight: 600, color: item.color }}>{item.name}</p>
                          <p className="mono" style={{ fontSize: '13px', marginTop: '2px' }}>
                            {item.value} Events ({pct}%)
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

          {/* Custom Legend */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', marginTop: '10px' }}>
            {categoryData.map(cat => (
              <div key={cat.name} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '12px' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                  <span style={{ width: '10px', height: '10px', borderRadius: '2px', backgroundColor: cat.color }} />
                  <span style={{ color: 'var(--text-muted)' }}>{cat.name}</span>
                </div>
                <span className="mono" style={{ fontWeight: 700, color: '#ffffff' }}>{cat.value}</span>
              </div>
            ))}
          </div>
        </div>

      </div>

      {/* Second Row: Sector Sensitivity Bar Chart + Live News Feed */}
      <div style={{ display: 'grid', gridTemplateColumns: '1.4fr 1fr', gap: '20px' }}>
        
        {/* Sector Sensitivity Bar Chart */}
        <div className="glass-card" style={{ padding: '20px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px' }}>
            <div>
              <h2 style={{ fontSize: '15px', fontWeight: 700, color: '#ffffff' }}>
                Sector Composite Sensitivity Comparison
              </h2>
              <p style={{ fontSize: '12px', color: 'var(--text-muted)', marginTop: '2px' }}>
                Average sensitivity score across Colombo Stock Exchange sectors
              </p>
            </div>
            <span className="badge badge-neutral mono">CROSS-SECTOR SENSITIVITY</span>
          </div>

          <div style={{ height: '260px', width: '100%' }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={sector_summary} margin={{ top: 10, right: 10, left: -10, bottom: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e2c4d" vertical={false} />
                <XAxis 
                  dataKey="sector" 
                  stroke="#64748b" 
                  fontSize={10} 
                  interval={0}
                  angle={-15}
                  textAnchor="end"
                  tickLine={false} 
                />
                <YAxis stroke="#64748b" fontSize={11} tickLine={false} />
                <Tooltip 
                  content={({ active, payload, label }) => {
                    if (active && payload && payload.length) {
                      const item = payload[0].payload;
                      return (
                        <div className="custom-tooltip">
                          <p style={{ fontSize: '12px', fontWeight: 700, color: '#ffffff' }}>{label}</p>
                          <p className="mono" style={{ fontSize: '12px', color: '#00f0ff', marginTop: '4px' }}>
                            Composite Score: {item.avg_composite_score}
                          </p>
                          <p className="mono" style={{ fontSize: '11px', color: '#f59e0b', marginTop: '2px' }}>
                            Policy Sens: {item.avg_policy}
                          </p>
                          <p className="mono" style={{ fontSize: '11px', color: '#f43f5e' }}>
                            Arrest Sens: {item.avg_arrest}
                          </p>
                          <p className="mono" style={{ fontSize: '11px', color: '#3b82f6' }}>
                            Election Sens: {item.avg_election}
                          </p>
                        </div>
                      );
                    }
                    return null;
                  }}
                />
                <Bar dataKey="avg_composite_score" fill="#3b82f6" radius={[4, 4, 0, 0]} name="Composite Score" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Recent Collected News Stream */}
        <div className="glass-card" style={{ padding: '20px', display: 'flex', flexDirection: 'column' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '14px' }}>
            <div>
              <h2 style={{ fontSize: '15px', fontWeight: 700, color: '#ffffff' }}>
                Live Sri Lankan News Feed
              </h2>
              <p style={{ fontSize: '12px', color: 'var(--text-muted)', marginTop: '2px' }}>
                Classified Sri Lankan institutional & media reports
              </p>
            </div>
            <span className="pulse-dot" title="Auto-updating news listener" />
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', overflowY: 'auto', maxHeight: '280px' }}>
            {recent_news && recent_news.length > 0 ? (
              recent_news.map((art, idx) => (
                <div 
                  key={idx}
                  style={{
                    padding: '10px',
                    borderRadius: '8px',
                    background: 'rgba(13, 21, 39, 0.7)',
                    border: '1px solid var(--border-color)',
                    fontSize: '12px'
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '4px' }}>
                    <span className={`badge ${
                      art.category === 'GOVERNMENT_POLICY' ? 'badge-policy' :
                      art.category === 'POLITICAL_ARREST' ? 'badge-arrest' : 'badge-election'
                    }`} style={{ fontSize: '9px' }}>
                      {art.category ? art.category.replace('_', ' ') : 'POLITICAL NEWS'}
                    </span>
                    <span style={{ fontSize: '10px', color: 'var(--text-dim)' }}>
                      {art.published_date ? art.published_date.slice(0, 10) : ''}
                    </span>
                  </div>
                  <h4 style={{ fontSize: '12px', fontWeight: 600, color: '#f1f5f9', lineHeight: 1.3 }}>
                    {art.headline}
                  </h4>
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: '6px', fontSize: '10px', color: 'var(--text-dim)' }}>
                    <span>Source: {art.source_name || 'Ada Derana / Daily Mirror'}</span>
                    <span style={{ color: art.sentiment_score > 0.05 ? '#10b981' : art.sentiment_score < -0.05 ? '#f43f5e' : '#94a3b8' }}>
                      Sentiment: {art.sentiment_score ? Number(art.sentiment_score).toFixed(2) : '0.00'}
                    </span>
                  </div>
                </div>
              ))
            ) : (
              <p style={{ fontSize: '12px', color: 'var(--text-muted)' }}>No recent news articles loaded.</p>
            )}
          </div>
        </div>

      </div>

    </div>
  );
}
