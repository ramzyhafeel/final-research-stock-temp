import React, { useState, useEffect } from 'react';
import { 
  Radar, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, 
  ResponsiveContainer, PieChart, Pie, Cell, Tooltip, BarChart, Bar, CartesianGrid, XAxis, YAxis 
} from 'recharts';
import { Radar as RadarIcon, Award, Search, TrendingUp, Filter, Layers, ShieldCheck } from 'lucide-react';
import { fetchTopStocks } from '../api';

const SECTOR_COLORS = [
  '#00f0ff', '#3b82f6', '#10b981', '#f59e0b', '#8b5cf6', '#ec4899', '#06b6d4', '#84cc16'
];

export default function SensitivityRadar({ onSelectStock }) {
  const [stocks, setStocks] = useState([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState('');
  const [selectedStockForRadar, setSelectedStockForRadar] = useState(null);

  useEffect(() => {
    fetchTopStocks()
      .then(res => {
        const stk = res.stocks || [];
        setStocks(stk);
        if (stk.length > 0) {
          setSelectedStockForRadar(stk[0]);
        }
        setLoading(false);
      })
      .catch(err => {
        console.error(err);
        setLoading(false);
      });
  }, []);

  const filteredStocks = stocks.filter(s => 
    s.stock_symbol.toLowerCase().includes(search.toLowerCase()) ||
    s.company_name.toLowerCase().includes(search.toLowerCase()) ||
    s.sector.toLowerCase().includes(search.toLowerCase())
  );

  // Prepare Radar Data for selected stock (Normalized to 0-100 range)
  const radarData = selectedStockForRadar ? [
    { subject: 'Policy Sens', value: Math.min(Number((selectedStockForRadar.policy_sensitivity || 0).toFixed(1)), 100), fullMark: 100 },
    { subject: 'Arrest Sens', value: Math.min(Number((selectedStockForRadar.political_arrest_sensitivity || 0).toFixed(1)), 100), fullMark: 100 },
    { subject: 'Election Sens', value: Math.min(Number((selectedStockForRadar.election_sensitivity || 0).toFixed(1)), 100), fullMark: 100 },
    { subject: 'Market Beta (x60)', value: Math.min(Number(((selectedStockForRadar.market_beta || 1.1) * 60).toFixed(1)), 100), fullMark: 100 },
    { subject: 'Composite (x0.2)', value: Math.min(Number(((selectedStockForRadar.composite_sensitivity_score || 0) * 0.2).toFixed(1)), 100), fullMark: 100 },
  ] : [];

  // Sector breakdown count
  const sectorCounts = {};
  stocks.forEach(s => {
    sectorCounts[s.sector] = (sectorCounts[s.sector] || 0) + 1;
  });
  const sectorData = Object.entries(sectorCounts).map(([k, v], idx) => ({
    name: k,
    value: v,
    color: SECTOR_COLORS[idx % SECTOR_COLORS.length]
  }));

  // Top 10 stocks by composite sensitivity for bar chart
  const top10Ranked = [...stocks].sort((a, b) => b.composite_sensitivity_score - a.composite_sensitivity_score).slice(0, 10);

  return (
    <div style={{ padding: '24px', maxWidth: '1440px', margin: '0 auto', display: 'flex', flexDirection: 'column', gap: '24px' }}>
      
      {/* Header Banner */}
      <div className="glass-card" style={{ padding: '20px', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div>
          <h2 style={{ fontSize: '18px', fontWeight: 800, color: '#ffffff', display: 'flex', alignItems: 'center', gap: '10px' }}>
            <RadarIcon size={22} color="#00f0ff" />
            Top 20 Scientifically Selected Equities & Multi-Dimensional Sensitivity Radar
          </h2>
          <p style={{ fontSize: '12px', color: 'var(--text-muted)', marginTop: '4px' }}>
            Ranked by Composite Sensitivity Score across 141 verified political shocks (2000–2025)
          </p>
        </div>
        <span className="badge badge-neutral mono">248 EQUITIES SCREENED • 20 SELECTED</span>
      </div>

      {/* Visual Analytics Row: Radar + Sector Donut + Top 10 Bar Chart */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '20px' }}>
        
        {/* Radar Spider Chart */}
        <div className="glass-card" style={{ padding: '20px', display: 'flex', flexDirection: 'column' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
            <div>
              <h3 style={{ fontSize: '15px', fontWeight: 700, color: '#ffffff' }}>
                Multi-Axis Sensitivity Profile
              </h3>
              <p style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                Viewing: <strong style={{ color: '#00f0ff' }}>{selectedStockForRadar?.stock_symbol}</strong> ({selectedStockForRadar?.company_name})
              </p>
            </div>
            
            <select
              value={selectedStockForRadar?.stock_symbol || ''}
              onChange={e => {
                const s = stocks.find(stk => stk.stock_symbol === e.target.value);
                setSelectedStockForRadar(s);
              }}
              style={{
                padding: '6px 10px',
                background: 'var(--bg-secondary)',
                border: '1px solid var(--border-color)',
                borderRadius: '8px',
                color: '#ffffff',
                fontSize: '12px',
                fontWeight: 600
              }}
            >
              {stocks.map(s => (
                <option key={s.stock_symbol} value={s.stock_symbol}>
                  {s.stock_symbol} ({s.composite_sensitivity_score})
                </option>
              ))}
            </select>
          </div>

          <div style={{ height: '280px', width: '100%' }}>
            <ResponsiveContainer width="100%" height="100%">
              <RadarChart data={radarData}>
                <PolarGrid stroke="#1e2c4d" />
                <PolarAngleAxis dataKey="subject" stroke="#94a3b8" fontSize={11} />
                <PolarRadiusAxis angle={30} domain={[0, 100]} stroke="#475569" fontSize={9} />
                <Radar 
                  name={selectedStockForRadar?.stock_symbol || 'Sensitivity'} 
                  dataKey="value" 
                  stroke="#00f0ff" 
                  fill="#00f0ff" 
                  fillOpacity={0.35} 
                />
                <Tooltip 
                  content={({ active, payload }) => {
                    if (active && payload && payload.length) {
                      const d = payload[0].payload;
                      return (
                        <div className="custom-tooltip">
                          <p style={{ fontSize: '11px', color: '#94a3b8' }}>{d.subject}</p>
                          <p className="mono" style={{ fontSize: '13px', fontWeight: 700, color: '#00f0ff' }}>
                            Score: {d.value.toFixed(1)} / 100
                          </p>
                        </div>
                      );
                    }
                    return null;
                  }}
                />
              </RadarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Sector Composition Donut */}
        <div className="glass-card" style={{ padding: '20px', display: 'flex', flexDirection: 'column' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
            <div>
              <h3 style={{ fontSize: '15px', fontWeight: 700, color: '#ffffff' }}>
                Sector Representation in Top 20
              </h3>
              <p style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                Industry cluster diversification of sensitive assets
              </p>
            </div>
            <span className="badge badge-neutral mono">6 CLUSTERS</span>
          </div>

          <div style={{ height: '200px', width: '100%' }}>
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={sectorData}
                  cx="50%"
                  cy="50%"
                  innerRadius={50}
                  outerRadius={75}
                  paddingAngle={4}
                  dataKey="value"
                >
                  {sectorData.map((e, idx) => (
                    <Cell key={`cell-${idx}`} fill={e.color} stroke="#0d1527" strokeWidth={2} />
                  ))}
                </Pie>
                <Tooltip 
                  content={({ active, payload }) => {
                    if (active && payload && payload.length) {
                      const d = payload[0].payload;
                      return (
                        <div className="custom-tooltip">
                          <p style={{ fontSize: '11px', fontWeight: 600, color: d.color }}>{d.name}</p>
                          <p className="mono" style={{ fontSize: '12px', marginTop: '2px' }}>{d.value} Equities ({Math.round((d.value / 20) * 100)}%)</p>
                        </div>
                      );
                    }
                    return null;
                  }}
                />
              </PieChart>
            </ResponsiveContainer>
          </div>

          {/* Sector Legend */}
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '8px', marginTop: '8px' }}>
            {sectorData.map(s => (
              <div key={s.name} style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '11px' }}>
                <span style={{ width: '8px', height: '8px', borderRadius: '2px', backgroundColor: s.color }} />
                <span style={{ color: 'var(--text-muted)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{s.name}</span>
                <span className="mono" style={{ color: '#ffffff', fontWeight: 600, marginLeft: 'auto' }}>{s.value}</span>
              </div>
            ))}
          </div>
        </div>

      </div>

      {/* Full Top 20 Scientifically Ranked Equities Table */}
      <div className="glass-card" style={{ padding: '20px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px', flexWrap: 'wrap', gap: '12px' }}>
          <div>
            <h3 style={{ fontSize: '16px', fontWeight: 800, color: '#ffffff' }}>
              The 20 Scientifically Selected Equities (Full Metric Roster)
            </h3>
            <p style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
              Click any stock to update the Multi-Axis Radar view above
            </p>
          </div>

          <div style={{ position: 'relative', width: '240px' }}>
            <Search size={14} style={{ position: 'absolute', left: '10px', top: '10px', color: 'var(--text-dim)' }} />
            <input 
              type="text" 
              placeholder="Filter by symbol/sector..." 
              value={search}
              onChange={e => setSearch(e.target.value)}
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
        </div>

        <div style={{ overflowX: 'auto' }}>
          <table className="financial-table">
            <thead>
              <tr>
                <th>Rank</th>
                <th>Security Symbol</th>
                <th>Company Name</th>
                <th>Sector</th>
                <th>Composite Score</th>
                <th>Policy Sens</th>
                <th>Arrest Sens</th>
                <th>Election Sens</th>
                <th>Market Beta</th>
                <th>Latest Price</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {filteredStocks.map((s, idx) => (
                <tr 
                  key={s.stock_symbol}
                  onClick={() => setSelectedStockForRadar(s)}
                  style={{
                    cursor: 'pointer',
                    background: selectedStockForRadar?.stock_symbol === s.stock_symbol ? 'rgba(0, 240, 255, 0.08)' : 'transparent'
                  }}
                >
                  <td className="mono" style={{ fontWeight: 700, color: idx < 3 ? '#f59e0b' : '#94a3b8' }}>
                    #{s.sensitivity_rank || idx + 1}
                  </td>
                  <td className="mono" style={{ fontWeight: 700, color: '#00f0ff' }}>
                    {s.stock_symbol}
                  </td>
                  <td style={{ color: '#ffffff', fontWeight: 500 }}>
                    {s.company_name}
                  </td>
                  <td>
                    <span className="badge badge-neutral" style={{ fontSize: '10px' }}>
                      {s.sector}
                    </span>
                  </td>
                  <td>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                      <span className="mono" style={{ fontWeight: 700, color: '#10b981', minWidth: '35px' }}>
                        {s.composite_sensitivity_score}
                      </span>
                      <div style={{ width: '60px', height: '6px', background: 'rgba(255,255,255,0.1)', borderRadius: '3px', overflow: 'hidden' }}>
                        <div style={{ width: `${Math.min(s.composite_sensitivity_score, 100)}%`, height: '100%', background: '#10b981' }} />
                      </div>
                    </div>
                  </td>
                  <td className="mono" style={{ color: '#f59e0b' }}>{s.policy_sensitivity}</td>
                  <td className="mono" style={{ color: '#f43f5e' }}>{s.political_arrest_sensitivity}</td>
                  <td className="mono" style={{ color: '#3b82f6' }}>{s.election_sensitivity}</td>
                  <td className="mono" style={{ color: '#ffffff' }}>{s.market_beta?.toFixed(2)}</td>
                  <td className="mono" style={{ fontWeight: 700, color: '#ffffff' }}>
                    Rs. {s.latest_price?.toFixed(2)}
                  </td>
                  <td>
                    <button
                      className="btn-secondary"
                      style={{ padding: '3px 8px', fontSize: '10px' }}
                      onClick={(e) => {
                        e.stopPropagation();
                        if (onSelectStock) onSelectStock(s.stock_symbol);
                      }}
                    >
                      Analyze
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

    </div>
  );
}
