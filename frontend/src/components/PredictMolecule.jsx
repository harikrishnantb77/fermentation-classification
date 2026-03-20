import { useState } from 'react'
import ResultCard from './ResultCard'
import './PredictMolecule.css'

const API_URL = 'http://localhost:8000/api'

const EXAMPLES = [
  'Glucose',
  'Pyruvate',
  'Ethanol',
  'Acetaldehyde',
  'Fructose',
  'Lactate',
]

function PredictMolecule() {
  const [moleculeName, setMoleculeName] = useState('')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  const handleSubmit = async (e) => {
    e.preventDefault()
    const name = moleculeName.trim()
    if (!name) return

    setLoading(true)
    setError(null)
    setResult(null)

    try {
      const res = await fetch(`${API_URL}/predict/`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ molecule_name: name }),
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

  const handleExample = (name) => {
    setMoleculeName(name)
    setResult(null)
    setError(null)
  }

  return (
    <div className="predict-section">
      <div className="section-header fade-in-up">
        <h2 className="section-title">Predict Molecule Pathway</h2>
        <p className="section-desc">
          Enter a molecule name (e.g. <strong>Glucose</strong>). We'll look up its SMILES structure,
          classify which fermentation pathway it belongs to, and find related transformations.
        </p>
      </div>

      <form onSubmit={handleSubmit} className="input-form glass-card fade-in-up delay-1">
        <div className="input-row">
          <div className="input-icon">🧪</div>
          <input
            id="molecule-input"
            type="text"
            className="molecule-input"
            placeholder="Enter molecule name (e.g. Glucose, Pyruvate, Ethanol...)"
            value={moleculeName}
            onChange={(e) => setMoleculeName(e.target.value)}
            disabled={loading}
            autoComplete="off"
          />
          <button
            id="predict-btn"
            type="submit"
            className="submit-btn"
            disabled={loading || !moleculeName.trim()}
          >
            {loading ? (
              <span className="spinner" />
            ) : (
              <>
                <span>Predict</span>
                <span className="btn-arrow">→</span>
              </>
            )}
          </button>
        </div>

        <div className="examples">
          <span className="examples-label">Try:</span>
          {EXAMPLES.map((name) => (
            <button
              key={name}
              type="button"
              className="example-chip"
              onClick={() => handleExample(name)}
            >
              {name}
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

      {result && <ResultCard data={result} />}
    </div>
  )
}

export default PredictMolecule
