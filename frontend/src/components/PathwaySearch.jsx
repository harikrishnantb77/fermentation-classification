import { useState } from 'react'
import './PathwaySearch.css'

const API_URL = 'http://localhost:8000/api'

const EXAMPLE_PAIRS = [
  { reactant: 'Glucose', product: 'Pyruvate' },
  { reactant: 'Pyruvate', product: 'Acetaldehyde' },
  { reactant: 'Glucose', product: 'Ethanol' },
]

function PathwaySearch() {
  const [reactant, setReactant] = useState('')
  const [product, setProduct] = useState('')
  const [expectedType, setExpectedType] = useState('multi-step')
  const [maxSteps, setMaxSteps] = useState(5)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  const handleSubmit = async (e) => {
    e.preventDefault()
    if (!reactant.trim() || !product.trim()) return

    setLoading(true)
    setError(null)
    setResult(null)

    try {
      const res = await fetch(`${API_URL}/search-detailed/`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          reactant_name: reactant.trim(),
          product_name: product.trim(),
          expected_type: expectedType,
          expected_max_steps: Number(maxSteps),
        }),
      })
      const data = await res.json()
      if (!res.ok) {
        setError(data.error || 'Something went wrong')
      } else {
        setResult(data)
      }
    } catch (err) {
      setError('Cannot connect to backend. Is the Django server running on port 8000?')
    } finally {
      setLoading(false)
    }
  }

  const handleExample = (pair) => {
    setReactant(pair.reactant)
    setProduct(pair.product)
    setResult(null)
    setError(null)
  }

  return (
    <div className="search-section">
      <div className="section-header fade-in-up">
        <h2 className="section-title">Multi-Step Pathway Search</h2>
        <p className="section-desc">
          Find a multi-step fermentation pathway between two compounds.
          The beam-search algorithm discovers intermediate steps using 16 Ridge regression transformers.
        </p>
      </div>

      <form onSubmit={handleSubmit} className="search-form glass-card fade-in-up delay-1">
        <div className="search-inputs">
          <div className="search-field">
            <label className="field-label" htmlFor="reactant-input">
              <span className="label-dot reactant-dot" />
              Reactant (Start)
            </label>
            <input
              id="reactant-input"
              type="text"
              className="search-input"
              placeholder="e.g. Glucose"
              value={reactant}
              onChange={(e) => setReactant(e.target.value)}
              disabled={loading}
              autoComplete="off"
            />
          </div>

          <div className="arrow-separator">
            <div className="arrow-line" />
            <div className="arrow-icon">→</div>
            <div className="arrow-line" />
          </div>

          <div className="search-field">
            <label className="field-label" htmlFor="product-input">
              <span className="label-dot product-dot" />
              Product (Target)
            </label>
            <input
              id="product-input"
              type="text"
              className="search-input"
              placeholder="e.g. Pyruvate"
              value={product}
              onChange={(e) => setProduct(e.target.value)}
              disabled={loading}
              autoComplete="off"
            />
          </div>
        </div>

        <div className="search-inputs details-row">
          <div className="search-field">
            <label className="field-label" htmlFor="expected-type">
              Expected Reaction Type
            </label>
            <input
              id="expected-type"
              type="text"
              className="search-input"
              value={expectedType}
              onChange={(e) => setExpectedType(e.target.value)}
              disabled={loading}
              autoComplete="off"
            />
          </div>

          <div className="search-field max-steps-field">
            <label className="field-label" htmlFor="max-steps">
              Max Steps
            </label>
            <input
              id="max-steps"
              type="number"
              min="1"
              max="10"
              className="search-input"
              value={maxSteps}
              onChange={(e) => setMaxSteps(e.target.value)}
              disabled={loading}
            />
          </div>
        </div>

        <button
          id="search-btn"
          type="submit"
          className="submit-btn search-submit"
          disabled={loading || !reactant.trim() || !product.trim()}
        >
          {loading ? (
            <span className="spinner" />
          ) : (
            <>
              <span>🔍</span>
              <span>Search Pathway</span>
            </>
          )}
        </button>

        <div className="examples">
          <span className="examples-label">Try:</span>
          {EXAMPLE_PAIRS.map((pair, i) => (
            <button
              key={i}
              type="button"
              className="example-chip"
              onClick={() => handleExample(pair)}
            >
              {pair.reactant} → {pair.product}
            </button>
          ))}
        </div>
      </form>

      {error && (
        <div className="error-banner fade-in-up">
          <span className="error-icon">⚠️</span>
          <span>{error}</span>
        </div>
      )}

      {result && (
        <div className="search-result fade-in-up">
          {/* ── Status banner ── */}
          <div className={`result-status ${result.found ? 'status-found' : 'status-best-effort'}`}>
            <div className="status-icon">{result.found ? '✅' : '🔶'}</div>
            <div className="status-text">
              <strong>{result.found ? 'Pathway Found!' : 'Best Effort Result'}</strong>
              <span className="status-meta">
                {result.steps} step{result.steps !== 1 ? 's' : ''} · Similarity: {(result.similarity * 100).toFixed(1)}%
                {result.pathway_details ? ` · Score: ${result.pathway_details.score.toFixed(4)}` : ''}
              </span>
            </div>
          </div>

          {/* ── SMILES info ── */}
          {result.reactant_smiles && (
            <div className="smiles-info glass-card">
              <div className="smiles-row">
                <span className="smiles-label">Reactant SMILES:</span>
                <code className="smiles-value mono">{result.reactant_smiles}</code>
              </div>
              {result.product_smiles && (
                <div className="smiles-row">
                  <span className="smiles-label">Product SMILES:</span>
                  <code className="smiles-value mono">{result.product_smiles}</code>
                </div>
              )}
              {result.reactant_meta && result.product_meta && (
                <>
                  <div className="smiles-row">
                    <span className="smiles-label">Reactant Meta:</span>
                    <span className="smiles-value">
                      {result.reactant_meta.formula} · MW={result.reactant_meta.mw} · C={result.reactant_meta.carbons}
                    </span>
                  </div>
                  <div className="smiles-row">
                    <span className="smiles-label">Product Meta:</span>
                    <span className="smiles-value">
                      {result.product_meta.formula} · MW={result.product_meta.mw} · C={result.product_meta.carbons}
                    </span>
                  </div>
                </>
              )}
              {result.expected && (
                <div className="smiles-row">
                  <span className="smiles-label">Expected:</span>
                  <span className="smiles-value">
                    {result.expected.reaction_type} (max {result.expected.max_steps} steps)
                  </span>
                </div>
              )}
            </div>
          )}

          {result.mlp_prediction && (
            <div className="pathway-flow glass-card">
              <h3 className="flow-title">MLP Prediction</h3>
              <div className="pred-grid">
                <div className="pred-main">
                  <strong>{result.mlp_prediction.reaction_type}</strong>
                  <span>conf={result.mlp_prediction.confidence.toFixed(4)}</span>
                </div>
                <div className="pred-top3">
                  {result.mlp_prediction.top3?.map((item, idx) => (
                    <div className="pred-row" key={`${item.reaction_type}-${idx}`}>
                      <span className="pred-type">
                        {item.reaction_type}{item.is_top1 ? ' ◄' : ''}
                      </span>
                      <span className="pred-prob">{item.probability.toFixed(4)}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* ── Pathway visualization ── */}
          <div className="pathway-flow glass-card">
            <h3 className="flow-title">Reaction Pathway</h3>
            <div className="flow-steps">
              {result.pathway && result.pathway.map((compound, i) => (
                <div key={i} className="flow-step fade-in-up" style={{ animationDelay: `${i * 0.12}s` }}>
                  {i > 0 && (
                    <div className="flow-connector">
                      <div className="connector-line" />
                      <div className="connector-label">Step {i}</div>
                      <div className="connector-line" />
                    </div>
                  )}
                  <div className={`compound-card ${i === 0 ? 'start' : i === result.pathway.length - 1 ? 'end' : 'intermediate'}`}>
                    <div className="compound-index">
                      {i === 0 ? 'START' : i === result.pathway.length - 1 ? 'END' : `#${i}`}
                    </div>
                    <div className="compound-name">{compound.name}</div>
                    <code className="compound-smiles mono">{compound.smiles}</code>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {result.pathway_details?.steps?.length > 0 && (
            <div className="pathway-flow glass-card">
              <h3 className="flow-title">Step-by-Step Details</h3>
              <div className="details-list">
                {result.pathway_details.steps.map((step) => (
                  <div key={step.step_number} className="detail-card">
                    <div className="detail-head">
                      <strong>Step {step.step_number}: {step.reaction_type}</strong>
                      <span>Step Sim: {step.step_similarity.toFixed(4)}</span>
                    </div>
                    <div className="detail-row"><span>Enzyme:</span><span>{step.enzyme}</span></div>
                    <div className="detail-row"><span>Rule ID:</span><span>{step.rule_id}</span></div>
                    <div className="detail-row"><span>Reactant:</span><code className="mono">{step.reactant}</code></div>
                    <div className="detail-row"><span>Reactant Meta:</span><span>{step.reactant_meta.formula} · MW={step.reactant_meta.mw} · C={step.reactant_meta.carbons}</span></div>
                    <div className="detail-row"><span>Product:</span><code className="mono">{step.product}</code></div>
                    <div className="detail-row"><span>Product Meta:</span><span>{step.product_meta.formula} · MW={step.product_meta.mw} · C={step.product_meta.carbons}</span></div>
                    <div className="detail-row"><span>Carbon Δ:</span><span>{step.carbon_delta >= 0 ? '+' : ''}{step.carbon_delta}</span></div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {result.checks && (
            <div className="pathway-flow glass-card">
              <h3 className="flow-title">Validation Checks</h3>
              <div className="detail-row">
                <span>Within step limit:</span>
                <span>{result.checks.pathway_within_step_limit ? '✓ Yes' : '✗ No'}</span>
              </div>
              <div className="detail-row">
                <span>Chemical validity:</span>
                <span>
                  {result.checks.chemical_validity?.passed ?? 0}/
                  {result.checks.chemical_validity?.total ?? 0} checks passed
                </span>
              </div>
              {result.checks.chemical_validity?.issues?.length > 0 && (
                <div className="issues-list">
                  {result.checks.chemical_validity.issues.map((issue, idx) => (
                    <div className="issue-item" key={idx}>⚠ {issue}</div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

export default PathwaySearch
