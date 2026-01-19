import { useState, useEffect } from 'react'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar, Legend } from 'recharts'
import { evaluationApi, EvaluationRun } from '../api/client'

export default function EvaluationView() {
  const [runs, setRuns] = useState<EvaluationRun[]>([])
  const [selectedRuns, setSelectedRuns] = useState<number[]>([])
  const [loading, setLoading] = useState(true)
  const [creating, setCreating] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [errorBreakdown, setErrorBreakdown] = useState<Record<string, { count: number; frequency: number; examples: Array<{ conversation_id: number }> }> | null>(null)

  // New run form
  const [newRunName, setNewRunName] = useState('')
  const [newRunModel, setNewRunModel] = useState('grok')
  const [newRunPrompt, setNewRunPrompt] = useState('zero_shot')
  const [newRunSplit, setNewRunSplit] = useState<string>('')

  useEffect(() => {
    loadRuns()
  }, [])

  const loadRuns = async () => {
    try {
      setLoading(true)
      const res = await evaluationApi.listRuns()
      setRuns(res.data)
    } catch (err) {
      setError('Failed to load evaluation runs')
      console.error(err)
    } finally {
      setLoading(false)
    }
  }

  const handleCreateRun = async () => {
    if (!newRunName.trim()) {
      setError('Please enter a run name')
      return
    }

    try {
      setCreating(true)
      await evaluationApi.createRun({
        name: newRunName,
        model_used: newRunModel,
        prompt_version: newRunPrompt,
        test_split: newRunSplit || undefined,
      })
      setNewRunName('')
      await loadRuns()
    } catch (err) {
      setError('Failed to create evaluation run')
      console.error(err)
    } finally {
      setCreating(false)
    }
  }

  const loadErrorBreakdown = async (runId: number) => {
    try {
      const res = await evaluationApi.getErrorBreakdown(runId)
      setErrorBreakdown(res.data)
    } catch (err) {
      console.error('Failed to load error breakdown', err)
    }
  }

  const toggleRunSelection = (runId: number) => {
    if (selectedRuns.includes(runId)) {
      setSelectedRuns(selectedRuns.filter(id => id !== runId))
    } else {
      setSelectedRuns([...selectedRuns, runId])
      loadErrorBreakdown(runId)
    }
  }

  const formatMetric = (value: number | null | undefined) => {
    if (value === null || value === undefined) return 'N/A'
    return value.toFixed(3)
  }

  // Prepare radar chart data for comparison
  const comparisonData = selectedRuns.length > 0 ? [
    { metric: 'Sentiment Accuracy', ...Object.fromEntries(selectedRuns.map(id => {
      const run = runs.find(r => r.id === id)
      return [run?.name || id, (run?.metrics.sentiment_balanced_accuracy || 0) * 100]
    }))},
    { metric: 'Clustering ARI', ...Object.fromEntries(selectedRuns.map(id => {
      const run = runs.find(r => r.id === id)
      return [run?.name || id, ((run?.metrics.clustering_ari || 0) + 1) * 50] // Normalize -1 to 1 -> 0 to 100
    }))},
    { metric: 'Gaps F1', ...Object.fromEntries(selectedRuns.map(id => {
      const run = runs.find(r => r.id === id)
      return [run?.name || id, (run?.metrics.gaps_f1 || 0) * 100]
    }))},
    { metric: 'LLM Judge', ...Object.fromEntries(selectedRuns.map(id => {
      const run = runs.find(r => r.id === id)
      return [run?.name || id, (run?.metrics.llm_judge_avg_score || 0) * 20] // Scale 1-5 to 0-100
    }))},
  ] : []

  const selectedRunNames = selectedRuns.map(id => runs.find(r => r.id === id)?.name || `Run ${id}`)
  const colors = ['#3b82f6', '#ef4444', '#22c55e', '#f97316']

  return (
    <div className="space-y-6">
      <div className="flex justify-between items-center">
        <h1 className="text-2xl font-bold text-gray-900">Model Evaluation</h1>
      </div>

      {error && (
        <div className="bg-red-50 border border-red-200 rounded-lg p-4 text-red-700">
          {error}
          <button onClick={() => setError(null)} className="ml-4 underline">Dismiss</button>
        </div>
      )}

      {/* Create new run */}
      <div className="bg-white rounded-lg shadow p-6">
        <h2 className="text-lg font-semibold mb-4">Create Evaluation Run</h2>
        <div className="grid grid-cols-1 md:grid-cols-5 gap-4 items-end">
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Run Name</label>
            <input
              type="text"
              value={newRunName}
              onChange={(e) => setNewRunName(e.target.value)}
              placeholder="e.g., Grok Zero-shot v1"
              className="w-full border rounded px-3 py-2"
            />
          </div>
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Model</label>
            <select
              value={newRunModel}
              onChange={(e) => setNewRunModel(e.target.value)}
              className="w-full border rounded px-3 py-2"
            >
              <option value="grok">Grok</option>
              <option value="gemini">Gemini</option>
              <option value="ensemble">Ensemble</option>
            </select>
          </div>
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Prompt Version</label>
            <select
              value={newRunPrompt}
              onChange={(e) => setNewRunPrompt(e.target.value)}
              className="w-full border rounded px-3 py-2"
            >
              <option value="zero_shot">Zero-shot</option>
              <option value="few_shot">Few-shot</option>
              <option value="chain_of_thought">Chain of Thought</option>
            </select>
          </div>
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Test Split</label>
            <select
              value={newRunSplit}
              onChange={(e) => setNewRunSplit(e.target.value)}
              className="w-full border rounded px-3 py-2"
            >
              <option value="">All Splits</option>
              <option value="normal">Normal</option>
              <option value="ambiguous">Ambiguous</option>
              <option value="time_spike">Time Spike</option>
              <option value="hard_cases">Hard Cases</option>
            </select>
          </div>
          <button
            onClick={handleCreateRun}
            disabled={creating}
            className="px-4 py-2 bg-blue-600 text-white rounded hover:bg-blue-700 disabled:opacity-50"
          >
            {creating ? 'Creating...' : 'Run Evaluation'}
          </button>
        </div>
      </div>

      {/* Evaluation runs table */}
      <div className="bg-white rounded-lg shadow p-6">
        <h2 className="text-lg font-semibold mb-4">Evaluation Runs</h2>
        {loading ? (
          <div className="flex justify-center py-8">
            <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-blue-600"></div>
          </div>
        ) : runs.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-gray-200">
              <thead className="bg-gray-50">
                <tr>
                  <th className="px-3 py-3 text-left text-xs font-medium text-gray-500 uppercase">Select</th>
                  <th className="px-3 py-3 text-left text-xs font-medium text-gray-500 uppercase">Name</th>
                  <th className="px-3 py-3 text-left text-xs font-medium text-gray-500 uppercase">Model</th>
                  <th className="px-3 py-3 text-left text-xs font-medium text-gray-500 uppercase">Prompt</th>
                  <th className="px-3 py-3 text-left text-xs font-medium text-gray-500 uppercase">Split</th>
                  <th className="px-3 py-3 text-left text-xs font-medium text-gray-500 uppercase">Sentiment MAE</th>
                  <th className="px-3 py-3 text-left text-xs font-medium text-gray-500 uppercase">Cluster ARI</th>
                  <th className="px-3 py-3 text-left text-xs font-medium text-gray-500 uppercase">Gaps F1</th>
                  <th className="px-3 py-3 text-left text-xs font-medium text-gray-500 uppercase">LLM Judge</th>
                  <th className="px-3 py-3 text-left text-xs font-medium text-gray-500 uppercase">Examples</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-200">
                {runs.map((run) => (
                  <tr key={run.id} className={selectedRuns.includes(run.id) ? 'bg-blue-50' : ''}>
                    <td className="px-3 py-3">
                      <input
                        type="checkbox"
                        checked={selectedRuns.includes(run.id)}
                        onChange={() => toggleRunSelection(run.id)}
                        className="h-4 w-4 text-blue-600 rounded"
                      />
                    </td>
                    <td className="px-3 py-3 text-sm font-medium text-gray-900">{run.name}</td>
                    <td className="px-3 py-3 text-sm text-gray-600">{run.model_used}</td>
                    <td className="px-3 py-3 text-sm text-gray-600">{run.prompt_version}</td>
                    <td className="px-3 py-3 text-sm text-gray-600">{run.test_split || 'all'}</td>
                    <td className="px-3 py-3 text-sm text-gray-600">{formatMetric(run.metrics.sentiment_mae)}</td>
                    <td className="px-3 py-3 text-sm text-gray-600">{formatMetric(run.metrics.clustering_ari)}</td>
                    <td className="px-3 py-3 text-sm text-gray-600">{formatMetric(run.metrics.gaps_f1)}</td>
                    <td className="px-3 py-3 text-sm text-gray-600">{formatMetric(run.metrics.llm_judge_avg_score)}</td>
                    <td className="px-3 py-3 text-sm text-gray-600">{run.num_examples || 0}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="text-gray-500 text-center py-8">
            No evaluation runs yet. Create one above.
          </div>
        )}
      </div>

      {/* Comparison visualization */}
      {selectedRuns.length > 0 && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {/* Radar chart */}
          <div className="bg-white rounded-lg shadow p-6">
            <h2 className="text-lg font-semibold mb-4">Model Comparison</h2>
            <ResponsiveContainer width="100%" height={350}>
              <RadarChart data={comparisonData}>
                <PolarGrid />
                <PolarAngleAxis dataKey="metric" tick={{ fontSize: 12 }} />
                <PolarRadiusAxis angle={30} domain={[0, 100]} />
                {selectedRunNames.map((name, index) => (
                  <Radar
                    key={name}
                    name={name}
                    dataKey={name}
                    stroke={colors[index % colors.length]}
                    fill={colors[index % colors.length]}
                    fillOpacity={0.2}
                  />
                ))}
                <Legend />
              </RadarChart>
            </ResponsiveContainer>
          </div>

          {/* Bar chart comparison */}
          <div className="bg-white rounded-lg shadow p-6">
            <h2 className="text-lg font-semibold mb-4">Metrics Comparison</h2>
            <ResponsiveContainer width="100%" height={350}>
              <BarChart
                data={[
                  { metric: 'Sentiment Bal. Acc.', ...Object.fromEntries(selectedRuns.map(id => {
                    const run = runs.find(r => r.id === id)
                    return [run?.name || id, run?.metrics.sentiment_balanced_accuracy || 0]
                  }))},
                  { metric: 'Clustering ARI', ...Object.fromEntries(selectedRuns.map(id => {
                    const run = runs.find(r => r.id === id)
                    return [run?.name || id, run?.metrics.clustering_ari || 0]
                  }))},
                  { metric: 'Gaps F1', ...Object.fromEntries(selectedRuns.map(id => {
                    const run = runs.find(r => r.id === id)
                    return [run?.name || id, run?.metrics.gaps_f1 || 0]
                  }))},
                ]}
              >
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="metric" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 1]} />
                <Tooltip />
                <Legend />
                {selectedRunNames.map((name, index) => (
                  <Bar key={name} dataKey={name} fill={colors[index % colors.length]} />
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Error breakdown */}
      {errorBreakdown && (
        <div className="bg-white rounded-lg shadow p-6">
          <h2 className="text-lg font-semibold mb-4">Error Breakdown</h2>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            {Object.entries(errorBreakdown).map(([category, data]) => (
              <div key={category} className="p-4 border rounded-lg">
                <div className="font-medium text-gray-900 text-sm">
                  {category.replace(/_/g, ' ')}
                </div>
                <div className="text-2xl font-bold text-red-600 mt-1">
                  {data.count}
                </div>
                <div className="text-xs text-gray-500">
                  {(data.frequency * 100).toFixed(1)}% of examples
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
