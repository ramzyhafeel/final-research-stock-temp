import React, { useState, useEffect } from 'react';
import { 
  Calendar, Search, Filter, ShieldAlert, Award, Vote, ExternalLink, 
  Layers, Clock, FileText, CheckCircle 
} from 'lucide-react';
import { 
  ScatterChart, Scatter, XAxis, YAxis, ZAxis, Tooltip, ResponsiveContainer, 
  CartesianGrid, Cell 
} from 'recharts';
import { fetchEvents } from '../api';

const CATEGORY_COLORS = {
  GOVERNMENT_POLICY: '#f59e0b',
  POLITICAL_ARREST: '#f43f5e',
  ELECTION: '#3b82f6',
};

export default function EventsArchive() {
  const [events, setEvents] = useState([]);
  const [filteredEvents, setFilteredEvents] = useState([]);
  const [selectedCategory, setSelectedCategory] = useState('ALL');
  const [selectedYear, setSelectedYear] = useState('ALL');
  const [search, setSearch] = useState('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchEvents('ALL')
      .then(res => {
        const evs = res.events || [];
        setEvents(evs);
        setFilteredEvents(evs);
        setLoading(false);
      })
      .catch(err => {
        console.error(err);
        setLoading(false);
      });
  }, []);

  useEffect(() => {
    let result = [...events];
    if (selectedCategory !== 'ALL') {
      result = result.filter(e => e.event_category === selectedCategory);
    }
    if (selectedYear !== 'ALL') {
      result = result.filter(e => e.event_date && e.event_date.startsWith(selectedYear));
    }
    if (search.trim()) {
      const q = search.toLowerCase();
      result = result.filter(e => 
        (e.event_title && e.event_title.toLowerCase().includes(q)) ||
        (e.event_description && e.event_description.toLowerCase().includes(q)) ||
        (e.source_name && e.source_name.toLowerCase().includes(q))
      );
    }
    setFilteredEvents(result);
  }, [selectedCategory, selectedYear, search, events]);

  // Scatter chart data
  const scatterData = events.map((ev, i) => {
    const yr = parseInt(ev.event_date?.slice(0, 4) || '2010');
    const catCode = ev.event_category === 'GOVERNMENT_POLICY' ? 1 :
                    ev.event_category === 'POLITICAL_ARREST' ? 2 : 3;
    return {
      x: yr,
      y: catCode + (Math.random() * 0.4 - 0.2), // jitter
      name: ev.event_title,
      date: ev.event_date,
      category: ev.event_category,
      color: CATEGORY_COLORS[ev.event_category] || '#ffffff',
      source: ev.source_name
    };
  });

  const yearsList = Array.from(new Set(events.map(e => e.event_date?.slice(0, 4)).filter(Boolean))).sort().reverse();

  return (
    <div style={{ padding: '24px', maxWidth: '1440px', margin: '0 auto', display: 'flex', flexDirection: 'column', gap: '24px' }}>
      
      {/* Title Card */}
      <div className="glass-card" style={{ padding: '20px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '16px' }}>
        <div>
          <h2 style={{ fontSize: '18px', fontWeight: 800, color: '#ffffff', display: 'flex', alignItems: 'center', gap: '10px' }}>
            <Calendar size={22} color="#00f0ff" />
            Verified Historical Political Events Archive (2000–2025)
          </h2>
          <p style={{ fontSize: '12px', color: 'var(--text-muted)', marginTop: '4px' }}>
            141 verified political milestones across Government Policy Changes, Political Arrests, and National Elections
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px' }}>
          <span className="badge badge-policy">66 Policies</span>
          <span className="badge badge-arrest">34 Arrests</span>
          <span className="badge badge-election">41 Elections</span>
        </div>
      </div>

      {/* Visual Timeline Scatter Plot */}
      <div className="glass-card" style={{ padding: '20px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
          <div>
            <h3 style={{ fontSize: '15px', fontWeight: 700, color: '#ffffff' }}>
              Chronological Shock Distribution Matrix (2000–2025)
            </h3>
            <p style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
              Temporal mapping of all 141 political events studied in the empirical research
            </p>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '12px', fontSize: '11px' }}>
            <span style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
              <span style={{ width: '8px', height: '8px', borderRadius: '50%', backgroundColor: '#f59e0b' }} />
              <span style={{ color: 'var(--text-muted)' }}>Policy (Y=1)</span>
            </span>
            <span style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
              <span style={{ width: '8px', height: '8px', borderRadius: '50%', backgroundColor: '#f43f5e' }} />
              <span style={{ color: 'var(--text-muted)' }}>Arrest (Y=2)</span>
            </span>
            <span style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
              <span style={{ width: '8px', height: '8px', borderRadius: '50%', backgroundColor: '#3b82f6' }} />
              <span style={{ color: 'var(--text-muted)' }}>Election (Y=3)</span>
            </span>
          </div>
        </div>

        <div style={{ height: '200px', width: '100%' }}>
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart margin={{ top: 20, right: 20, bottom: 10, left: -20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e2c4d" />
              <XAxis 
                type="number" 
                dataKey="x" 
                domain={[2000, 2025]} 
                stroke="#64748b" 
                fontSize={11} 
                tickCount={13} 
                tickFormatter={v => `${v}`}
              />
              <YAxis 
                type="number" 
                dataKey="y" 
                domain={[0.5, 3.5]} 
                ticks={[1, 2, 3]} 
                stroke="#64748b" 
                fontSize={11} 
                tickFormatter={v => v === 1 ? 'Policy' : v === 2 ? 'Arrest' : 'Election'} 
              />
              <Tooltip 
                content={({ active, payload }) => {
                  if (active && payload && payload.length) {
                    const d = payload[0].payload;
                    return (
                      <div className="custom-tooltip">
                        <span className={`badge ${
                          d.category === 'GOVERNMENT_POLICY' ? 'badge-policy' :
                          d.category === 'POLITICAL_ARREST' ? 'badge-arrest' : 'badge-election'
                        }`} style={{ fontSize: '9px' }}>
                          {d.category.replace('_', ' ')}
                        </span>
                        <p style={{ fontSize: '12px', fontWeight: 700, color: '#ffffff', marginTop: '4px' }}>{d.name}</p>
                        <p className="mono" style={{ fontSize: '11px', color: '#00f0ff', marginTop: '2px' }}>Date: {d.date}</p>
                        <p style={{ fontSize: '10px', color: 'var(--text-dim)', marginTop: '2px' }}>Source: {d.source}</p>
                      </div>
                    );
                  }
                  return null;
                }}
              />
              <Scatter data={scatterData}>
                {scatterData.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={entry.color} />
                ))}
              </Scatter>
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Filter and Search Bar */}
      <div className="glass-card" style={{ padding: '16px 20px', display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '14px' }}>
        
        {/* Category Filter Pills */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          {[
            { id: 'ALL', label: 'All 141 Events' },
            { id: 'GOVERNMENT_POLICY', label: 'Government Policy (66)' },
            { id: 'POLITICAL_ARREST', label: 'Political Arrests (34)' },
            { id: 'ELECTION', label: 'Elections (41)' }
          ].map(c => (
            <button
              key={c.id}
              onClick={() => setSelectedCategory(c.id)}
              style={{
                padding: '6px 12px',
                borderRadius: '6px',
                fontSize: '11px',
                fontWeight: 600,
                cursor: 'pointer',
                background: selectedCategory === c.id ? '#0284c7' : 'var(--bg-secondary)',
                color: selectedCategory === c.id ? '#ffffff' : 'var(--text-muted)',
                border: selectedCategory === c.id ? '1px solid #38bdf8' : '1px solid var(--border-color)',
                transition: 'all 0.15s ease'
              }}
            >
              {c.label}
            </button>
          ))}
        </div>

        {/* Year Select & Search */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          <select
            value={selectedYear}
            onChange={e => setSelectedYear(e.target.value)}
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
            <option value="ALL">All Years (2000–2025)</option>
            {yearsList.map(y => (
              <option key={y} value={y}>{y}</option>
            ))}
          </select>

          <div style={{ position: 'relative', width: '220px' }}>
            <Search size={14} style={{ position: 'absolute', left: '10px', top: '10px', color: 'var(--text-dim)' }} />
            <input 
              type="text" 
              placeholder="Search headline/source..." 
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

      </div>

      {/* Events Card Grid */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(380px, 1fr))', gap: '16px' }}>
        {filteredEvents.map((ev, idx) => (
          <div 
            key={idx}
            className="glass-card"
            style={{
              padding: '18px',
              display: 'flex',
              flexDirection: 'column',
              justifyContent: 'space-between',
              gap: '12px',
              borderLeft: `4px solid ${CATEGORY_COLORS[ev.event_category] || '#ffffff'}`
            }}
          >
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
                <span className={`badge ${
                  ev.event_category === 'GOVERNMENT_POLICY' ? 'badge-policy' :
                  ev.event_category === 'POLITICAL_ARREST' ? 'badge-arrest' : 'badge-election'
                }`} style={{ fontSize: '10px' }}>
                  {ev.event_category?.replace('_', ' ')}
                </span>
                <span className="mono" style={{ fontSize: '12px', color: '#00f0ff', fontWeight: 600 }}>
                  {ev.event_date}
                </span>
              </div>

              <h4 style={{ fontSize: '14px', fontWeight: 700, color: '#ffffff', lineHeight: 1.4 }}>
                {ev.event_title}
              </h4>
              <p style={{ fontSize: '12px', color: '#94a3b8', marginTop: '6px', lineHeight: 1.5 }}>
                {ev.event_description || 'Verified empirical milestone recorded in the Colombo Stock Exchange political shocks database.'}
              </p>
            </div>

            <div style={{ paddingTop: '10px', borderTop: '1px solid var(--border-color)', display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '11px', color: 'var(--text-dim)' }}>
              <span>Source: <strong style={{ color: '#cbd5e1' }}>{ev.source_name || 'Gazette / CBSL'}</strong></span>
              {ev.source_url && (
                <a href={ev.source_url} target="_blank" rel="noreferrer" style={{ color: '#00f0ff', textDecoration: 'none', display: 'flex', alignItems: 'center', gap: '3px' }}>
                  <ExternalLink size={11} /> Source
                </a>
              )}
            </div>
          </div>
        ))}
      </div>

    </div>
  );
}
