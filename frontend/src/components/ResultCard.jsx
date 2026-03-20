import './ResultCard.css'

const PATHWAY_COLORS = {
  1: { color: 'var(--accent-emerald)', bg: 'rgba(16, 185, 129, 0.1)', border: 'rgba(16, 185, 129, 0.25)' },
  2: { color: 'var(--accent-cyan)', bg: 'rgba(6, 182, 212, 0.1)', border: 'rgba(6, 182, 212, 0.25)' },
  3: { color: 'var(--accent-amber)', bg: 'rgba(245, 158, 11, 0.1)', border: 'rgba(245, 158, 11, 0.25)' },
  4: { color: 'var(--accent-violet)', bg: 'rgba(139, 92, 246, 0.1)', border: 'rgba(139, 92, 246, 0.25)' },
}

const PATHWAY_ICONS = {
  1: '🍬',  // Glycolysis
  2: '🔥',  // Pyruvate
  3: '⚡',  // Propanoate
  4: '🧈',  // Butanoate
}

function ResultCard({ data }) {
  if (!data) return null

  const { molecule_name, smiles, classification, pathway_search } = data
  const pathwayStyle = classification ? PATHWAY_COLORS[classification.pathway_id] || PATHWAY_COLORS[1] : null
  const pathwayIcon = classification ? PATHWAY_ICONS[classification.pathway_id] || '🧬' : null

  return (
    <div className="result-card fade-in-up">
      {/* ── Molecule info ── */}
      <div className="result-header glass-card">
        <div className="result-molecule">
          <div className="molecule-badge">🧬</div>
          <div>
            <h3 className="molecule-name">{molecule_name}</h3>
            <code className="molecule-smiles mono">{smiles}</code>
          </div>
        </div>
      </div>

      {/* ── Classification result ── */}
      {classification && (
        <div
          className="classification-card glass-card"
          style={{
            borderColor: pathwayStyle.border,
            background: pathwayStyle.bg,
          }}
        >
          <div className="classification-icon">{pathwayIcon}</div>
          <div className="classification-info">
            <div className="classification-label">Predicted Pathway</div>
            <div className="classification-name" style={{ color: pathwayStyle.color }}>
              {classification.pathway_name}
            </div>
            <div className="classification-desc">
              {classification.pathway_description}
            </div>
          </div>
          <div
            className="pathway-id-badge"
            style={{ background: pathwayStyle.bg, color: pathwayStyle.color, borderColor: pathwayStyle.border }}
          >
            #{classification.pathway_id}
          </div>
        </div>
      )}

      {/* ── Pathway search result ── */}
      {pathway_search && (
        <div className="pathway-section glass-card">
          <h4 className="pathway-section-title">
            Pathway Analysis
            <span className={`pathway-badge ${pathway_search.found ? 'found' : 'not-found'}`}>
              {pathway_search.found ? '✓ Found' : '○ Best Effort'}
            </span>
          </h4>

          <div className="pathway-stats">
            <div className="stat">
              <span className="stat-value">{pathway_search.steps}</span>
              <span className="stat-label">Steps</span>
            </div>
            <div className="stat">
              <span className="stat-value">{(pathway_search.similarity * 100).toFixed(1)}%</span>
              <span className="stat-label">Similarity</span>
            </div>
            <div className="stat">
              <span className="stat-value">{pathway_search.pathway?.length || 0}</span>
              <span className="stat-label">Compounds</span>
            </div>
          </div>

          {pathway_search.pathway && pathway_search.pathway.length > 0 && (
            <div className="pathway-compounds">
              {pathway_search.pathway.map((compound, i) => (
                <div
                  key={i}
                  className="pathway-compound fade-in-up"
                  style={{ animationDelay: `${0.3 + i * 0.1}s` }}
                >
                  <div className="compound-num">{i + 1}</div>
                  <div className="compound-detail">
                    <span className="compound-compound-name">{compound.name}</span>
                    <code className="compound-compound-smiles mono">{compound.smiles}</code>
                  </div>
                  {i < pathway_search.pathway.length - 1 && (
                    <div className="compound-arrow">↓</div>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

export default ResultCard
