import React from 'react';
import { Download, FileSpreadsheet, FileText, Presentation, ShieldCheck, CheckCircle2 } from 'lucide-react';
import { getDownloadUrl } from '../api';

export default function Downloads() {
  const artifacts = [
    {
      id: 'master_excel',
      title: 'CSE Political News Master Dataset (20 Sheets)',
      filename: 'CSE_Political_News_Master_Dataset.xlsx',
      type: 'XLSX',
      size: '12.4 MB',
      icon: FileSpreadsheet,
      color: '#10b981',
      description: 'Comprehensive 20-sheet Excel workbook containing raw stocks, cleaned trades, verified political events, event-stock impact studies, Top 20 sensitivity rankings, feature matrices, walk-forward splits, model metrics, ablation results, and metadata.'
    },
    {
      id: 'research_report',
      title: 'Academic Research Thesis (49 Sections)',
      filename: 'Final_Research_Report.docx',
      type: 'DOCX',
      size: '1.2 MB',
      icon: FileText,
      color: '#3b82f6',
      description: 'Full-length 49-section academic dissertation covering Literature Review, Sri Lankan Political History, Market Microstructure, Event Study Methodology, Two-Stage NLP Classifier, XGBoost Walk-Forward Validation, and Viva Defense alignment.'
    },
    {
      id: 'presentation',
      title: 'Research Presentation Deck (30 Slides)',
      filename: 'CSE_NewsPredict_Research_Presentation.pptx',
      type: 'PPTX',
      size: '2.8 MB',
      icon: Presentation,
      color: '#f59e0b',
      description: 'Professional 30-slide slide deck structured for academic evaluation and oral defense. Covers research motivation, quantitative findings, model comparisons, live system demonstration, and future work.'
    },
    {
      id: 'viva_qa',
      title: 'Viva Defense Comprehensive Guide (40+ Q&As)',
      filename: 'Viva_Questions_and_Answers.docx',
      type: 'DOCX',
      size: '450 KB',
      icon: ShieldCheck,
      color: '#8b5cf6',
      description: 'Exhaustive examination preparation guide containing 40+ rigorous questions across Methodology, Market Microstructure, NLP Classification, Time-Series Machine Learning, and Practical Limitations.'
    },
    {
      id: 'top_stocks',
      title: 'Top 20 Selected Stocks Dataset',
      filename: 'Top_20_Selected_Stocks.xlsx',
      type: 'XLSX',
      size: '380 KB',
      icon: FileSpreadsheet,
      color: '#10b981',
      description: 'Detailed rankings and sensitivity metrics for the 20 Colombo Stock Exchange equities exhibiting highest empirical responsiveness to political shocks.'
    },
    {
      id: 'events',
      title: 'Verified Political Events Dataset (2000–2025)',
      filename: 'Combined_Political_Events.xlsx',
      type: 'XLSX',
      size: '250 KB',
      icon: FileSpreadsheet,
      color: '#10b981',
      description: 'Master catalog of 141 verified Sri Lankan political shocks: 66 Government Policy changes, 34 Political Arrests, and 41 National Elections with source citations.'
    },
    {
      id: 'technical_doc',
      title: 'System Technical Architecture & API Manual',
      filename: 'Technical_Documentation.docx',
      type: 'DOCX',
      size: '620 KB',
      icon: FileText,
      color: '#00f0ff',
      description: 'Comprehensive software engineering manual detailing the pipeline architecture, SQLite schema, FastAPI REST endpoints, and Vite React frontend specifications.'
    },
    {
      id: 'user_guide',
      title: 'CSE NewsPredict User Operation Guide',
      filename: 'User_Guide.docx',
      type: 'DOCX',
      size: '410 KB',
      icon: FileText,
      color: '#00f0ff',
      description: 'Step-by-step user handbook for navigating the React dashboard, configuring custom policy simulations, inspecting event markers, and interpreting SHAP feature attributions.'
    }
  ];

  return (
    <div style={{ padding: '24px', maxWidth: '1440px', margin: '0 auto', display: 'flex', flexDirection: 'column', gap: '24px' }}>
      
      {/* Title Card */}
      <div className="glass-card" style={{ padding: '20px', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div>
          <h2 style={{ fontSize: '18px', fontWeight: 800, color: '#ffffff', display: 'flex', alignItems: 'center', gap: '10px' }}>
            <Download size={22} color="#00f0ff" />
            Research Artifacts & Academic Deliverables Center
          </h2>
          <p style={{ fontSize: '12px', color: 'var(--text-muted)', marginTop: '4px' }}>
            One-click direct downloads of all master Excel datasets, research thesis, presentation slides, and examination resources
          </p>
        </div>
        <span className="badge badge-neutral mono">8 VERIFIED ARTIFACTS</span>
      </div>

      {/* Artifacts Grid */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(420px, 1fr))', gap: '18px' }}>
        {artifacts.map((art) => {
          const Icon = art.icon;
          const downloadUrl = getDownloadUrl(art.id);

          return (
            <div 
              key={art.id}
              className="glass-card"
              style={{
                padding: '22px',
                display: 'flex',
                flexDirection: 'column',
                justifyContent: 'space-between',
                gap: '14px'
              }}
            >
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                    <div style={{ 
                      width: '36px', 
                      height: '36px', 
                      borderRadius: '8px', 
                      background: `rgba(${art.color === '#10b981' ? '16, 185, 129' : art.color === '#3b82f6' ? '59, 130, 246' : art.color === '#f59e0b' ? '245, 158, 11' : '0, 240, 255'}, 0.15)`,
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      border: `1px solid ${art.color}`
                    }}>
                      <Icon size={20} color={art.color} />
                    </div>
                    <div>
                      <span className="badge" style={{ fontSize: '9px', background: 'var(--bg-secondary)', color: 'var(--text-muted)' }}>
                        {art.type} FORMAT
                      </span>
                    </div>
                  </div>
                  <span className="mono" style={{ fontSize: '11px', color: 'var(--text-dim)' }}>
                    {art.size}
                  </span>
                </div>

                <h3 style={{ fontSize: '15px', fontWeight: 700, color: '#ffffff', lineHeight: 1.4 }}>
                  {art.title}
                </h3>
                <p style={{ fontSize: '12px', color: '#94a3b8', marginTop: '6px', lineHeight: 1.5 }}>
                  {art.description}
                </p>
              </div>

              <div style={{ paddingTop: '12px', borderTop: '1px solid var(--border-color)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span className="mono" style={{ fontSize: '11px', color: 'var(--text-dim)' }}>
                  {art.filename}
                </span>

                <a 
                  href={downloadUrl}
                  download={art.filename}
                  className="btn-primary"
                  style={{ textDecoration: 'none', padding: '6px 14px', fontSize: '12px' }}
                >
                  <Download size={14} />
                  <span>Download</span>
                </a>
              </div>
            </div>
          );
        })}
      </div>

    </div>
  );
}
