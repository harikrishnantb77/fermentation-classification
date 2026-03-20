import { useState } from 'react'
import Header from './components/Header'
import PredictMolecule from './components/PredictMolecule'
import PathwaySearch from './components/PathwaySearch'
import './App.css'

const TABS = [
  { id: 'predict', label: 'Predict Molecule', icon: '🧬' },
  { id: 'search', label: 'Pathway Search', icon: '🔬' },
]

function App() {
  const [activeTab, setActiveTab] = useState('predict')

  return (
    <div className="app">
      <Header />
      <main className="main-content">
        <nav className="tab-bar">
          {TABS.map((tab) => (
            <button
              key={tab.id}
              id={`tab-${tab.id}`}
              className={`tab-btn ${activeTab === tab.id ? 'active' : ''}`}
              onClick={() => setActiveTab(tab.id)}
            >
              <span className="tab-icon">{tab.icon}</span>
              <span className="tab-label">{tab.label}</span>
            </button>
          ))}
        </nav>

        <div className="tab-content fade-in-up">
          {activeTab === 'predict' && <PredictMolecule />}
          {activeTab === 'search' && <PathwaySearch />}
        </div>
      </main>
    </div>
  )
}

export default App
