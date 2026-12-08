import React, { useState, useEffect } from 'react';
import Navbar from './components/Navbar';
import Overview from './components/Overview';
import StockExplorer from './components/StockExplorer';
import NewsPrediction from './components/NewsPrediction';
import SensitivityRadar from './components/SensitivityRadar';
import EventsArchive from './components/EventsArchive';
import ModelEvaluation from './components/ModelEvaluation';
import Downloads from './components/Downloads';
import { fetchOverview, triggerNewsFetch } from './api';

export default function App() {
  const [activeTab, setActiveTab] = useState('overview');
  const [marketSummary, setMarketSummary] = useState(null);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [selectedStockForExplorer, setSelectedStockForExplorer] = useState('COMB.N0000');

  useEffect(() => {
    fetchOverview()
      .then(d => {
        if (d && d.market) {
          setMarketSummary(d.market);
        }
      })
      .catch(console.error);
  }, []);

  const handleRefreshNews = async () => {
    setIsRefreshing(true);
    try {
      await triggerNewsFetch();
      const ov = await fetchOverview();
      if (ov && ov.market) setMarketSummary(ov.market);
      alert('Live news collection completed! New Sri Lankan articles scanned and indexed.');
    } catch (err) {
      alert(`News scan error: ${err.message}`);
    } finally {
      setIsRefreshing(false);
    }
  };

  const handleSelectStock = (symbol) => {
    setSelectedStockForExplorer(symbol);
    setActiveTab('explorer');
  };

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column', background: 'var(--bg-primary)' }}>
      {/* Top Navbar */}
      <Navbar 
        activeTab={activeTab} 
        setActiveTab={setActiveTab} 
        marketSummary={marketSummary} 
        onRefreshNews={handleRefreshNews}
        isRefreshing={isRefreshing}
      />

      {/* Main Content Area */}
      <main style={{ flex: 1, paddingBottom: '40px' }}>
        {activeTab === 'overview' && (
          <Overview onSelectStock={handleSelectStock} />
        )}
        {activeTab === 'explorer' && (
          <StockExplorer initialSymbol={selectedStockForExplorer} />
        )}
        {activeTab === 'prediction' && (
          <NewsPrediction />
        )}
        {activeTab === 'radar' && (
          <SensitivityRadar onSelectStock={handleSelectStock} />
        )}
        {activeTab === 'events' && (
          <EventsArchive />
        )}
        {activeTab === 'models' && (
          <ModelEvaluation />
        )}
        {activeTab === 'downloads' && (
          <Downloads />
        )}
      </main>

      {/* Footer */}
      <footer style={{ 
        borderTop: '1px solid var(--border-color)', 
        background: 'var(--bg-secondary)', 
        padding: '20px 24px', 
        fontSize: '12px', 
        color: 'var(--text-dim)',
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center',
        flexWrap: 'wrap',
        gap: '12px'
      }}>
        <div>
          <strong style={{ color: '#ffffff' }}>CSE NewsPredict</strong> — Colombo Stock Exchange Political News-Driven Stock Market Prediction System (2000–2025).
          <p style={{ marginTop: '2px' }}>Academic Research viva defense prototype. Zero paid APIs • Real public RSS & historical CSE archives.</p>
        </div>
        <div style={{ display: 'flex', gap: '16px' }}>
          <span>Machine Learning: XGBoost & SHAP</span>
          <span>•</span>
          <span>Event Study: Market Model [-120, -21]</span>
          <span>•</span>
          <span>Sample: 549,603 rows</span>
        </div>
      </footer>
    </div>
  );
}
