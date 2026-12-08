import React, { useState, useEffect } from 'react';
import { 
  AreaChart, Area, BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, 
  CartesianGrid, ReferenceLine, ReferenceDot 
} from 'recharts';
import { 
  Search, Calendar, TrendingUp, TrendingDown, AlertCircle, Info, ExternalLink,
  ShieldAlert, Award, FileText, BarChart2, Filter
} from 'lucide-react';
import { fetchTopStocks, fetchStockHistory } from '../api';

const CATEGORY_COLORS = {
  GOVERNMENT_POLICY: '#f59e0b',
  POLITICAL_ARREST: '#f43f5e',
  ELECTION: '#3b82f6',
};

export default function StockExplorer({ initialSymbol = 'COMB.N0000' }) {
  const [stocks, setStocks] = useState([]);
  const [selectedSymbol, setSelectedSymbol] = useState(initialSymbol);
  const [range, setRange] = useState('1Y');
  const [historyData, setHistoryData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [selectedEvent, setSelectedEvent] = useState(null);
  const [searchQuery, setSearchQuery] = useState('');

  // Load Top 20 Stocks
  useEffect(() => {
    fetchTopStocks()
      .then(res => {
        setStocks(res.stocks || []);
        setLoading(false);
      })
      .catch(err => {
        console.error(err);
        setLoading(false);
      });
  }, []);

  // Load Stock Price History & Event Overlays
  useEffect(() => {
    if (!selectedSymbol) return;
    setLoadingHistory(true);
    fetchStockHistory(selectedSymbol, range)
      .then(res => {
        setHistoryData(res);
        setLoadingHistory(false);
        if (res.events && res.events.length > 0) {
          setSelectedEvent(res.events[0]);
        } else {
          setSelectedEvent(null);
        }
      })
      .catch(err => {
        console.error(err);
        setLoadingHistory(false);
      });
  }, [selectedSymbol, range]);

  const filteredStocks = stocks.filter(s => 
    s.stock_symbol.toLowerCase().includes(searchQuery.toLowerCase()) ||
    s.company_name.toLowerCase().includes(searchQuery.toLowerCase())
  );

  const activeStock = stocks.find(s => s.stock_symbol === selectedSymbol) || historyData;

  // Calculate statistics from prices
  const prices = historyData?.prices || [];
  const events = historyData?.events || [];
  const latestPrice = historyData?.latest_price || 0;
  const changePct = historyData?.change_pct || 0;

  // Up/down day counts
  let upDays = 0;
  let downDays = 0;
  let maxGain = 0;
  let maxLoss = 0;
  for (let i = 1; i < prices.length; i++) {
    const diff = prices[i].close - prices[i - 1].close;
    const pct = (diff / prices[i - 1].close) * 100;
    if (diff > 0) upDays++;
    else if (diff < 0) downDays++;
    if (pct > maxGain) maxGain = pct;
    if (pct < maxLoss) maxLoss = pct;
  }

  return (
    <div style={{ padding: '24px', maxWidth: '1440px', margin: '0 auto', display: 'flex', flexDirection: 'column', gap: '20px' }}>
      
      {/* Stock Selection Bar */}
      <div className="glass-card" style={{ padding: '16px 20px', display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '16px' }}>
        
        {/* Symbol Select & Search */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '16px', flex: 1, minWidth: '320px' }}>
          <div style={{ position: 'relative', width: '220px' }}>
            <Search size={14} style={{ position: 'absolute', left: '10px', top: '10px', color: 'var(--text-dim)' }} />
            <input 
              type="text" 
              placeholder="Search 20 equities..." 
              value={searchQuery}
              onChange={e => setSearchQuery(e.target.value)}
              style={{
                width: '100%',
                padding: '6px 10px 6px 32px',
                background: 'var(--bg-secondary)',
                border: '1px solid var(--border-color)',
                borderRadius: '8px',
                color: '#ffffff',
                fontSize: '12px'
              }}
            />
          </div>

          <select 
            value={selectedSymbol} 
            onChange={e => setSelectedSymbol(e.target.value)}
            style={{
              padding: '7px 12px',
              background: 'var(--bg-secondary)',
              border: '1px solid var(--border-color)',
              borderRadius: '8px',
              color: '#ffffff',
              fontSize: '13px',
              fontWeight: 600,
              minWidth: '240px',
              cursor: 'pointer'
            }}
          >
            {filteredStocks.map(s => (
              <option key={s.stock_symbol} value={s.stock_symbol}>
                {s.stock_symbol} — {s.company_name.slice(0, 24)} (Rs. {s.latest_price})
              </option>
            ))}
          </select>
        </div>

        {/* Timeframe Range Buttons */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px', background: 'var(--bg-secondary)', padding: '4px', borderRadius: '8px', border: '1px solid var(--border-color)' }}>
          {['1M', '6M', '1Y', '5Y', 'ALL'].map(r => (
            <button
              key={r}
              onClick={() => setRange(r)}
              style={{
                padding: '4px 12px',
                borderRadius: '6px',
                fontSize: '11px',
                fontWeight: 600,
                cursor: 'pointer',
                background: range === r ? '#00f0ff' : 'transparent',
                color: range === r ? '#070c18' : 'var(--text-muted)',
                border: 'none',
                transition: 'all 0.15s ease'
              }}
            >
              {r}
            </button>
          ))}
        </div>

      </div>

      {/* Main Stock Profile Header */}
      {historyData && (
        <div className="glass-card" style={{ padding: '20px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '16px' }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <span className="mono" style={{ fontSize: '22px', fontWeight: 800, color: '#ffffff' }}>
                {historyData.symbol}
              </span>
              <span className="badge badge-neutral">{historyData.sector}</span>
              <span className="badge" style={{ background: 'rgba(0, 240, 255, 0.1)', color: '#00f0ff', border: '1px solid rgba(0, 240, 255, 0.3)' }}>
                TOP 20 EQUITIES
              </span>
            </div>
            <p style={{ fontSize: '13px', color: 'var(--text-muted)', marginTop: '4px' }}>
              {historyData.company_name} • Colombo Stock Exchange Listed
            </p>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '24px' }}>
            <div>
              <p style={{ fontSize: '11px', color: 'var(--text-dim)', textAlign: 'right' }}>LATEST CLOSING PRICE</p>
              <div style={{ display: 'flex', alignItems: 'baseline', gap: '8px', justifyContent: 'flex-end' }}>
                <span className="mono" style={{ fontSize: '24px', fontWeight: 800, color: '#ffffff' }}>
                  LKR {latestPrice.toFixed(2)}
                </span>
                <span className="mono" style={{ fontSize: '13px', fontWeight: 700, color: changePct >= 0 ? '#10b981' : '#f43f5e', display: 'flex', alignItems: 'center' }}>
                  {changePct >= 0 ? <TrendingUp size={14} style={{ marginRight: '2px' }} /> : <TrendingDown size={14} style={{ marginRight: '2px' }} />}
                  {changePct >= 0 ? `+${changePct}%` : `${changePct}%`}
                </span>
              </div>
            </div>

            <div style={{ borderLeft: '1px solid var(--border-color)', paddingLeft: '20px', display: 'flex', gap: '16px' }}>
              <div>
                <p style={{ fontSize: '10px', color: 'var(--text-dim)' }}>RANGE HIGH</p>
                <p className="mono" style={{ fontSize: '14px', fontWeight: 700, color: '#10b981' }}>Rs. {historyData.range_high.toFixed(2)}</p>
              </div>
              <div>
                <p style={{ fontSize: '10px', color: 'var(--text-dim)' }}>RANGE LOW</p>
                <p className="mono" style={{ fontSize: '14px', fontWeight: 700, color: '#f43f5e' }}>Rs. {historyData.range_low.toFixed(2)}</p>
              </div>
              <div>
                <p style={{ fontSize: '10px', color: 'var(--text-dim)' }}>EVENT PINS</p>
                <p className="mono" style={{ fontSize: '14px', fontWeight: 700, color: '#f59e0b' }}>{events.length} Overlaid</p>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Main Dual-Chart: Price Series with Overlaid Event Pins & Volume Subchart */}
      <div className="glass-card" style={{ padding: '20px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '14px' }}>
          <div>
            <h3 style={{ fontSize: '15px', fontWeight: 700, color: '#ffffff', display: 'flex', alignItems: 'center', gap: '8px' }}>
              <TrendingUp size={18} color="#00f0ff" />
              Historical Price Series with Overlaid Political Event Markers
            </h3>
            <p style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
              Colored markers designate verified political shocks. Click markers or event cards below for quantitative event-study impact.
            </p>
          </div>

          {/* Event Category Color Legend */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '12px', fontSize: '11px' }}>
            <span style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
              <span style={{ width: '8px', height: '8px', borderRadius: '50%', backgroundColor: '#f59e0b' }} />
              <span style={{ color: 'var(--text-muted)' }}>Policy</span>
            </span>
            <span style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
              <span style={{ width: '8px', height: '8px', borderRadius: '50%', backgroundColor: '#f43f5e' }} />
              <span style={{ color: 'var(--text-muted)' }}>Arrest</span>
            </span>
            <span style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
              <span style={{ width: '8px', height: '8px', borderRadius: '50%', backgroundColor: '#3b82f6' }} />
              <span style={{ color: 'var(--text-muted)' }}>Election</span>
            </span>
          </div>
        </div>

        {loadingHistory ? (
          <div style={{ height: '360px', display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--text-muted)' }}>
            <p>Loading historical price records and aligning political events...</p>
          </div>
        ) : (
          <div>
            {/* Top Chart: Price with Event Markers */}
            <div style={{ height: '300px', width: '100%' }}>
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={prices} margin={{ top: 15, right: 15, left: 0, bottom: 0 }}>
                  <defs>
                    <linearGradient id="priceGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#00f0ff" stopOpacity={0.3}/>
                      <stop offset="95%" stopColor="#00f0ff" stopOpacity={0.0}/>
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e2c4d" vertical={false} />
                  <XAxis 
                    dataKey="date" 
                    stroke="#64748b" 
                    fontSize={10} 
                    tickLine={false} 
                    tickFormatter={v => v ? v.slice(0, 7) : ''}
                  />
                  <YAxis 
                    stroke="#64748b" 
                    fontSize={11} 
                    tickLine={false} 
                    domain={['auto', 'auto']}
                    tickFormatter={v => `Rs. ${v}`}
                  />
                  <Tooltip 
                    content={({ active, payload, label }) => {
                      if (active && payload && payload.length) {
                        const p = payload[0].payload;
                        // Check if an event occurred on this date
                        const matchingEv = events.find(e => e.event_date === label || e.effective_trading_date === label);
                        return (
                          <div className="custom-tooltip">
                            <p style={{ fontSize: '11px', color: 'var(--text-muted)' }}>{label}</p>
                            <p className="mono" style={{ fontSize: '14px', fontWeight: 700, color: '#00f0ff', marginTop: '2px' }}>
                              Close: Rs. {p.close.toFixed(2)}
                            </p>
                            <p className="mono" style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                              High: Rs. {p.high.toFixed(2)} • Low: Rs. {p.low.toFixed(2)}
                            </p>
                            <p className="mono" style={{ fontSize: '11px', color: 'var(--text-dim)', marginTop: '2px' }}>
                              Vol: {p.volume.toLocaleString()} shares
                            </p>
                            {matchingEv && (
                              <div style={{ marginTop: '8px', paddingTop: '6px', borderTop: '1px solid #2a3c63' }}>
                                <span className={`badge ${
                                  matchingEv.category === 'GOVERNMENT_POLICY' ? 'badge-policy' :
                                  matchingEv.category === 'POLITICAL_ARREST' ? 'badge-arrest' : 'badge-election'
                                }`} style={{ fontSize: '9px' }}>
                                  {matchingEv.category.replace('_', ' ')}
                                </span>
                                <p style={{ fontSize: '11px', color: '#ffffff', fontWeight: 600, marginTop: '4px' }}>
                                  {matchingEv.title}
                                </p>
                              </div>
                            )}
                          </div>
                        );
                      }
                      return null;
                    }}
                  />
                  <Area type="monotone" dataKey="close" stroke="#00f0ff" strokeWidth={2} fillOpacity={1} fill="url(#priceGrad)" />

                  {/* Overlaid Event Pins on the price curve */}
                  {events.map((ev, idx) => {
                    let matchedPoint = prices.find(p => p.date === ev.effective_trading_date || p.date === ev.event_date);
                    if (!matchedPoint && ev.effective_trading_date) {
                      const targetTs = new Date(ev.effective_trading_date).getTime();
                      matchedPoint = prices.find(p => {
                        const pts = new Date(p.date).getTime();
                        return Math.abs(pts - targetTs) <= 4 * 86400000;
                      });
                    }
                    if (!matchedPoint) return null;
                    const col = CATEGORY_COLORS[ev.category] || '#ffffff';
                    const isSelected = selectedEvent?.event_id === ev.event_id;
                    return (
                      <ReferenceDot
                        key={idx}
                        x={matchedPoint.date}
                        y={matchedPoint.close}
                        r={isSelected ? 8 : 5}
                        fill={col}
                        stroke={isSelected ? '#00f0ff' : '#ffffff'}
                        strokeWidth={isSelected ? 2.5 : 1.2}
                        onClick={() => setSelectedEvent(ev)}
                        style={{ cursor: 'pointer' }}
                      />
                    );
                  })}
                </AreaChart>
              </ResponsiveContainer>
            </div>

            {/* Bottom Subchart: Trading Volume Histogram */}
            <div style={{ height: '90px', width: '100%', marginTop: '6px' }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={prices} margin={{ top: 0, right: 15, left: 0, bottom: 0 }}>
                  <XAxis dataKey="date" hide={true} />
                  <YAxis stroke="#64748b" fontSize={9} tickLine={false} tickFormatter={v => `${(v / 1000).toFixed(0)}k`} />
                  <Tooltip 
                    content={({ active, payload, label }) => {
                      if (active && payload && payload.length) {
                        return (
                          <div className="custom-tooltip" style={{ padding: '6px 10px' }}>
                            <p style={{ fontSize: '10px', color: 'var(--text-muted)' }}>{label}</p>
                            <p className="mono" style={{ fontSize: '11px', color: '#38bdf8' }}>
                              Volume: {payload[0].value.toLocaleString()} shares
                            </p>
                          </div>
                        );
                      }
                      return null;
                    }}
                  />
                  <Bar dataKey="volume" fill="#1e3a5f" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </div>

      {/* Selected Event Impact Deep-Dive Panel */}
      {selectedEvent ? (
        <div className="glass-card" style={{ padding: '24px', border: '1px solid #38bdf8', background: 'rgba(18, 28, 51, 0.95)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '16px' }}>
            <div style={{ flex: 1 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '8px' }}>
                <span className={`badge ${
                  selectedEvent.category === 'GOVERNMENT_POLICY' ? 'badge-policy' :
                  selectedEvent.category === 'POLITICAL_ARREST' ? 'badge-arrest' : 'badge-election'
                }`}>
                  {selectedEvent.category.replace('_', ' ')}
                </span>
                <span style={{ fontSize: '12px', color: 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: '4px' }}>
                  <Calendar size={13} />
                  Event Date: <strong style={{ color: '#ffffff' }}>{selectedEvent.event_date}</strong>
                </span>
                <span style={{ fontSize: '12px', color: 'var(--text-dim)' }}>
                  Effective Trading Session: {selectedEvent.effective_trading_date}
                </span>
              </div>

              <h2 style={{ fontSize: '18px', fontWeight: 800, color: '#ffffff', lineHeight: 1.3 }}>
                {selectedEvent.title}
              </h2>
              <p style={{ fontSize: '13px', color: '#cbd5e1', marginTop: '8px', lineHeight: 1.5 }}>
                {selectedEvent.description || 'Verified political milestone recorded in historical archive.'}
              </p>

              <div style={{ display: 'flex', alignItems: 'center', gap: '16px', marginTop: '12px', fontSize: '12px', color: 'var(--text-dim)' }}>
                <span>Institutional Source: <strong style={{ color: '#94a3b8' }}>{selectedEvent.source_name || 'Government Gazette / Central Bank'}</strong></span>
                {selectedEvent.source_url && (
                  <a href={selectedEvent.source_url} target="_blank" rel="noreferrer" style={{ color: '#00f0ff', display: 'flex', alignItems: 'center', gap: '4px', textDecoration: 'none' }}>
                    <ExternalLink size={12} /> Verification Reference
                  </a>
                )}
              </div>
            </div>

            {/* Event Quantitative Impact Badges */}
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: '10px', minWidth: '320px' }}>
              
              <div style={{ background: 'var(--bg-secondary)', padding: '12px', borderRadius: '8px', border: '1px solid var(--border-color)' }}>
                <p style={{ fontSize: '11px', color: 'var(--text-dim)' }}>PRE-EVENT PRICE (t-1)</p>
                <p className="mono" style={{ fontSize: '16px', fontWeight: 800, color: '#ffffff', marginTop: '2px' }}>
                  Rs. {selectedEvent.price_t_minus_1 ? Number(selectedEvent.price_t_minus_1).toFixed(2) : 'N/A'}
                </p>
                <p style={{ fontSize: '10px', color: 'var(--text-muted)' }}>Event Day: Rs. {selectedEvent.price_t0 ? Number(selectedEvent.price_t0).toFixed(2) : 'N/A'}</p>
              </div>

              <div style={{ background: 'var(--bg-secondary)', padding: '12px', borderRadius: '8px', border: '1px solid var(--border-color)' }}>
                <p style={{ fontSize: '11px', color: 'var(--text-dim)' }}>1-DAY REACTION (t+1)</p>
                <p className="mono" style={{ 
                  fontSize: '16px', 
                  fontWeight: 800, 
                  color: (selectedEvent.stock_return_1d_pct || 0) >= 0 ? '#10b981' : '#f43f5e', 
                  marginTop: '2px' 
                }}>
                  {selectedEvent.stock_return_1d_pct != null ? `${selectedEvent.stock_return_1d_pct > 0 ? '+' : ''}${Number(selectedEvent.stock_return_1d_pct).toFixed(2)}%` : 'N/A'}
                </p>
                <p style={{ fontSize: '10px', color: 'var(--text-muted)' }}>Immediate trading session</p>
              </div>

              <div style={{ background: 'var(--bg-secondary)', padding: '12px', borderRadius: '8px', border: '1px solid var(--border-color)' }}>
                <p style={{ fontSize: '11px', color: 'var(--text-dim)' }}>5-DAY REACTION (t+5)</p>
                <p className="mono" style={{ 
                  fontSize: '16px', 
                  fontWeight: 800, 
                  color: (selectedEvent.stock_return_5d_pct || 0) >= 0 ? '#10b981' : '#f43f5e', 
                  marginTop: '2px' 
                }}>
                  {selectedEvent.stock_return_5d_pct != null ? `${selectedEvent.stock_return_5d_pct > 0 ? '+' : ''}${Number(selectedEvent.stock_return_5d_pct).toFixed(2)}%` : 'N/A'}
                </p>
                <p style={{ fontSize: '10px', color: 'var(--text-muted)' }}>1-week cumulative</p>
              </div>

              <div style={{ background: 'var(--bg-secondary)', padding: '12px', borderRadius: '8px', border: '1px solid var(--border-color)' }}>
                <p style={{ fontSize: '11px', color: 'var(--text-dim)' }}>ABNORMAL RETURN CAR[0, 5]</p>
                <p className="mono" style={{ 
                  fontSize: '16px', 
                  fontWeight: 800, 
                  color: (selectedEvent.car_0_5_pct || 0) >= 0 ? '#10b981' : '#f43f5e', 
                  marginTop: '2px' 
                }}>
                  {selectedEvent.car_0_5_pct != null ? `${selectedEvent.car_0_5_pct > 0 ? '+' : ''}${Number(selectedEvent.car_0_5_pct).toFixed(2)}%` : 'N/A'}
                </p>
                <p style={{ fontSize: '10px', color: 'var(--text-muted)' }}>Market Model Adjusted</p>
              </div>

            </div>
          </div>
        </div>
      ) : (
        <div className="glass-card" style={{ padding: '20px', textAlign: 'center', color: 'var(--text-muted)' }}>
          <p>No event selected. Click any colored event pin on the chart or select from the event table below.</p>
        </div>
      )}

      {/* Historical Events Filter Table for this Stock */}
      <div className="glass-card" style={{ padding: '20px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px' }}>
          <div>
            <h3 style={{ fontSize: '15px', fontWeight: 700, color: '#ffffff' }}>
              Historical Political Events Within Active Range ({events.length} Events)
            </h3>
            <p style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
              Click any event row to inspect pre/post price impacts and abnormal returns
            </p>
          </div>
        </div>

        <div style={{ overflowX: 'auto' }}>
          <table className="financial-table">
            <thead>
              <tr>
                <th>Event Date</th>
                <th>Category</th>
                <th>Event Headline & Source</th>
                <th>Base (t-1)</th>
                <th>Event (t0)</th>
                <th>1-Day Ret</th>
                <th>5-Day Ret</th>
                <th>Abnormal CAR[0,5]</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {events.length > 0 ? (
                events.map((ev, i) => (
                  <tr 
                    key={i} 
                    onClick={() => setSelectedEvent(ev)}
                    style={{ 
                      cursor: 'pointer',
                      background: selectedEvent?.event_id === ev.event_id ? 'rgba(0, 240, 255, 0.08)' : 'transparent' 
                    }}
                  >
                    <td className="mono" style={{ color: '#00f0ff', fontWeight: 600 }}>{ev.event_date}</td>
                    <td>
                      <span className={`badge ${
                        ev.category === 'GOVERNMENT_POLICY' ? 'badge-policy' :
                        ev.category === 'POLITICAL_ARREST' ? 'badge-arrest' : 'badge-election'
                      }`} style={{ fontSize: '9px' }}>
                        {ev.category.replace('_', ' ')}
                      </span>
                    </td>
                    <td style={{ maxWidth: '300px' }}>
                      <p style={{ fontWeight: 600, color: '#ffffff', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        {ev.title}
                      </p>
                      <p style={{ fontSize: '10px', color: 'var(--text-dim)' }}>{ev.source_name}</p>
                    </td>
                    <td className="mono">Rs. {ev.price_t_minus_1 ? Number(ev.price_t_minus_1).toFixed(2) : '-'}</td>
                    <td className="mono">Rs. {ev.price_t0 ? Number(ev.price_t0).toFixed(2) : '-'}</td>
                    <td className="mono" style={{ color: (ev.stock_return_1d_pct || 0) >= 0 ? '#10b981' : '#f43f5e', fontWeight: 600 }}>
                      {ev.stock_return_1d_pct != null ? `${ev.stock_return_1d_pct > 0 ? '+' : ''}${Number(ev.stock_return_1d_pct).toFixed(2)}%` : '-'}
                    </td>
                    <td className="mono" style={{ color: (ev.stock_return_5d_pct || 0) >= 0 ? '#10b981' : '#f43f5e', fontWeight: 600 }}>
                      {ev.stock_return_5d_pct != null ? `${ev.stock_return_5d_pct > 0 ? '+' : ''}${Number(ev.stock_return_5d_pct).toFixed(2)}%` : '-'}
                    </td>
                    <td className="mono" style={{ color: (ev.car_0_5_pct || 0) >= 0 ? '#10b981' : '#f43f5e', fontWeight: 600 }}>
                      {ev.car_0_5_pct != null ? `${ev.car_0_5_pct > 0 ? '+' : ''}${Number(ev.car_0_5_pct).toFixed(2)}%` : '-'}
                    </td>
                    <td>
                      <button 
                        className="btn-secondary" 
                        style={{ padding: '3px 8px', fontSize: '10px' }}
                        onClick={(e) => { e.stopPropagation(); setSelectedEvent(ev); }}
                      >
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={9} style={{ textAlign: 'center', color: 'var(--text-muted)', padding: '24px' }}>
                    No political events recorded within this specific timeframe. Try selecting "5Y" or "ALL".
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

    </div>
  );
}
