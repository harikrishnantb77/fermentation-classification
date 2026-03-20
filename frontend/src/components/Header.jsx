import './Header.css'

function Header() {
  return (
    <header className="header">
      <div className="header-inner">
        <div className="brand">
          <div className="brand-icon">⚗️</div>
          <div className="brand-text">
            <h1 className="brand-title">Fermentation Predictor</h1>
            <p className="brand-subtitle">AI-Powered Metabolic Pathway Classification</p>
          </div>
        </div>
        <div className="header-badges">
          <span className="badge badge-cyan">Random Forest</span>
          <span className="badge badge-violet">Transformer Array</span>
        </div>
      </div>
    </header>
  )
}

export default Header
