import React from 'react';
import { 
  BarChart3, 
  TrendingUp, 
  BrainCircuit, 
  Radar, 
  Calendar, 
  FileText, 
  Download, 
  RefreshCw,
  Activity,
  Layers
} from 'lucide-react';

export default function Navbar({ activeTab, setActiveTab, marketSummary, onRefreshNews, isRefreshing }) {
  const aspi = marketSummary?.aspi || 12450.80;
  const aspiChg = marketSummary?.aspi_change_pct || 0.42;
  const sl20 = marketSummary?.sp_sl20 || 3680.25;
  const sl20Chg = marketSummary?.sp_sl20_change_pct || -0.15;
  const status = marketSummary?.market_status || 'REGULAR_TRADING';

  const navItems = [
    { id: 'overview', label: 'Overview', icon: BarChart3 },
    { id: 'explorer', label: 'Stock Explorer & Events', icon: TrendingUp },
    { id: 'prediction', label: 'News Predictor', icon: BrainCircuit },
    { id: 'radar', label: 'Top 20 & Radar', icon: Radar },
    { id: 'events', label: 'Political Archive', icon: Calendar },
    { id: 'models', label: 'Model Benchmarks', icon: Layers },
    { id: 'downloads', label: 'Research Downloads', icon: Download },
  ];

  return (
    <header style={{ borderBottom: '1px solid var(--border-color)', background: 'var(--bg-secondary)', position: 'sticky', top: 0, zIndex: 50 }}>
      {/* Top Ticker Ribbon */}
      <div style={{ padding: '6px 24px', background: 'rgba(7, 12, 24, 0.8)', borderBottom: '1px solid rgba(30, 44, 77, 0.6)', display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: '12px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '20px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <span className="pulse-dot"></span>
            <span style={{ fontWeight: 600, color: '#10b981' }}>CSE {status}</span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <span style={{ color: 'var(--text-muted)' }}>ASPI:</span>
            <span className="mono" style={{ fontWeight: 700, color: '#00f0ff' }}>{aspi.toLocaleString(undefined, { minimumFractionDigits: 2 })}</span>
            <span className="mono" style={{ color: aspiChg >= 0 ? '#10b981' : '#f43f5e', fontWeight: 600 }}>
              {aspiChg >= 0 ? `+${aspiChg}%` : `${aspiChg}%`}
            </span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <span style={{ color: 'var(--text-muted)' }}>S&P SL20:</span>
            <span className="mono" style={{ fontWeight: 700, color: '#ffffff' }}>{sl20.toLocaleString(undefined, { minimumFractionDigits: 2 })}</span>
            <span className="mono" style={{ color: sl20Chg >= 0 ? '#10b981' : '#f43f5e', fontWeight: 600 }}>
              {sl20Chg >= 0 ? `+${sl20Chg}%` : `${sl20Chg}%`}
            </span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: 'var(--text-dim)' }}>
            <span>RESEARCH HORIZON: 2000–2025</span>
            <span>•</span>
            <span>SAMPLE: 549,603 OBSERVATIONS</span>
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          <button 
            onClick={onRefreshNews} 
            disabled={isRefreshing}
            className="btn-secondary" 
            style={{ padding: '4px 10px', fontSize: '11px', height: '26px' }}
            title="Scan Sri Lankan RSS & Institutional feeds"
          >
            <RefreshCw size={12} className={isRefreshing ? 'spin-anim' : ''} />
            <span>{isRefreshing ? 'Scanning Feeds...' : 'Scan Live News'}</span>
          </button>
        </div>
      </div>

      {/* Main Nav Header */}
      <div style={{ padding: '12px 24px', display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          <div style={{ 
            width: '38px', 
            height: '38px', 
            borderRadius: '10px', 
            background: 'linear-gradient(135deg, #0284c7 0%, #3b82f6 100%)', 
            display: 'flex', 
            alignItems: 'center', 
            justifyContent: 'center',
            boxShadow: '0 0 15px rgba(59, 130, 246, 0.4)'
          }}>
            <Activity size={22} color="#ffffff" />
          </div>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <h1 style={{ fontSize: '18px', fontWeight: 800, letterSpacing: '-0.3px', color: '#ffffff' }}>
                CSE <span style={{ color: '#00f0ff' }}>NewsPredict</span>
              </h1>
              <span className="badge badge-neutral" style={{ fontSize: '10px' }}>v1.0 RESEARCH SUITE</span>
            </div>
            <p style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
              Colombo Stock Exchange Political News Reaction & Machine Learning Forecasting
            </p>
          </div>
        </div>

        {/* Tab Navigation */}
        <nav style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          {navItems.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '8px',
                  padding: '8px 14px',
                  borderRadius: '8px',
                  fontSize: '13px',
                  fontWeight: isActive ? 600 : 500,
                  color: isActive ? '#00f0ff' : 'var(--text-muted)',
                  background: isActive ? 'rgba(0, 240, 255, 0.08)' : 'transparent',
                  border: isActive ? '1px solid rgba(0, 240, 255, 0.3)' : '1px solid transparent',
                  cursor: 'pointer',
                  transition: 'all 0.15s ease'
                }}
              >
                <Icon size={16} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>
    </header>
  );
}
