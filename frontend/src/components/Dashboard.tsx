import { useState, useEffect } from 'react'
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, BarChart, Bar, PieChart, Pie, Cell } from 'recharts'
import { analysisApi, conversationsApi, DashboardSummary, AnalysisJob } from '../api/client'

const COLORS = ['#ef4444', '#eab308', '#22c55e']
const CLUSTER_COLORS = ['#3b82f6', '#8b5cf6', '#ec4899', '#f97316', '#14b8a6', '#6366f1']

export default function Dashboard() {
  const [dashboard, setDashboard] = useState<DashboardSummary | null>(null)
  const [jobs, setJobs] = useState<AnalysisJob[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [ingesting, setIngesting] = useState(false)
  const [analyzing, setAnalyzing] = useState(false)
  const [showAnalysisModal, setShowAnalysisModal] = useState(false)
  const [selectedModel, setSelectedModel] = useState('grok')
  const [selectedPrompt, setSelectedPrompt] = useState('zero_shot')

  useEffect(() => {
    loadData()
    // Auto-refresh every 5 seconds
    const interval = setInterval(loadData, 5000)
    return () => clearInterval(interval)
  }, [])

  const loadData = async () => {
    try {
      setLoading(true)
      const [dashboardRes, jobsRes] = await Promise.all([
        analysisApi.getDashboard(3650),
        analysisApi.listJobs(),
      ])
      setDashboard(dashboardRes.data)
      setJobs(jobsRes.data)
    } catch (err) {
      setError('Failed to load dashboard data')
      console.error(err)
    } finally {
      setLoading(false)
    }
  }

  const handleIngest = async () => {
    try {
      setIngesting(true)
      await conversationsApi.ingest('twcs.csv', 1000)
      await loadData()
    } catch (err) {
      setError('Failed to ingest data')
      console.error(err)
    } finally {
      setIngesting(false)
    }
  }

  const handleAnalyze = async () => {
    try {
      setAnalyzing(true)
      setShowAnalysisModal(false)
      await analysisApi.createJob(selectedModel, selectedPrompt)
      await loadData()
    } catch (err) {
      setError('Failed to start analysis')
      console.error(err)
    } finally {
      setAnalyzing(false)
    }
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-600"></div>
      </div>
    )
  }

  if (error) {
    return (
      <div className="bg-red-50 border border-red-200 rounded-lg p-4 text-red-700">
        {error}
        <button onClick={loadData} className="ml-4 text-red-600 underline">
          Retry
        </button>
      </div>
    )
  }

  const sentimentPieData = dashboard ? [
    { name: 'Negative', value: dashboard.sentiment_distribution.negative },
    { name: 'Neutral', value: dashboard.sentiment_distribution.neutral },
    { name: 'Positive', value: dashboard.sentiment_distribution.positive },
  ] : []

  return (
    <div className="space-y-6">
      {/* Header with actions */}
      <div className="flex justify-between items-center">
        <h1 className="text-2xl font-bold text-gray-900">Dashboard</h1>
        <div className="space-x-3">
          <button
            onClick={handleIngest}
            disabled={ingesting}
            className="px-4 py-2 bg-green-600 text-white rounded-lg hover:bg-green-700 disabled:opacity-50"
          >
            {ingesting ? 'Ingesting...' : 'Ingest Data'}
          </button>
          <button
            onClick={() => setShowAnalysisModal(true)}
            disabled={analyzing}
            className="px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50"
          >
            {analyzing ? 'Starting...' : 'Start Analysis'}
          </button>
        </div>
      </div>

      {/* Stats cards */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <div className="bg-white rounded-lg shadow p-6">
          <div className="text-sm font-medium text-gray-500">Total Conversations</div>
          <div className="text-3xl font-bold text-gray-900">{dashboard?.total_conversations || 0}</div>
        </div>
        <div className="bg-white rounded-lg shadow p-6">
          <div className="text-sm font-medium text-gray-500">Analyzed</div>
          <div className="text-3xl font-bold text-blue-600">{dashboard?.analyzed_conversations || 0}</div>
        </div>
        <div className="bg-white rounded-lg shadow p-6">
          <div className="text-sm font-medium text-gray-500">Avg Sentiment</div>
          <div className={`text-3xl font-bold ${
            (dashboard?.avg_sentiment || 0) > 0.33 ? 'text-green-600' :
            (dashboard?.avg_sentiment || 0) < -0.33 ? 'text-red-600' : 'text-yellow-600'
          }`}>
            {(dashboard?.avg_sentiment || 0).toFixed(2)}
          </div>
        </div>
        <div className="bg-white rounded-lg shadow p-6">
          <div className="text-sm font-medium text-gray-500">Knowledge Gaps</div>
          <div className="text-3xl font-bold text-orange-600">{dashboard?.knowledge_gaps?.length || 0}</div>
        </div>
      </div>

      {/* Charts row */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Sentiment over time */}
        <div className="bg-white rounded-lg shadow p-6">
          <h2 className="text-lg font-semibold mb-4">Sentiment Over Time</h2>
          {dashboard?.sentiment_over_time && dashboard.sentiment_over_time.length > 0 ? (
            <ResponsiveContainer width="100%" height={250}>
              <LineChart data={dashboard.sentiment_over_time}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="date" tick={{ fontSize: 12 }} />
                <YAxis domain={[-1, 1]} />
                <Tooltip />
                <Line type="monotone" dataKey="avg_sentiment" stroke="#3b82f6" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <div className="h-64 flex items-center justify-center text-gray-500">
              No data available. Run analysis first.
            </div>
          )}
        </div>

        {/* Sentiment distribution */}
        <div className="bg-white rounded-lg shadow p-6">
          <h2 className="text-lg font-semibold mb-4">Sentiment Distribution</h2>
          {sentimentPieData.some(d => d.value > 0) ? (
            <ResponsiveContainer width="100%" height={250}>
              <PieChart>
                <Pie
                  data={sentimentPieData}
                  cx="50%"
                  cy="50%"
                  innerRadius={60}
                  outerRadius={100}
                  paddingAngle={2}
                  dataKey="value"
                  label={({ name, percent }) => `${name} ${(percent * 100).toFixed(0)}%`}
                >
                  {sentimentPieData.map((_, index) => (
                    <Cell key={`cell-${index}`} fill={COLORS[index]} />
                  ))}
                </Pie>
                <Tooltip />
              </PieChart>
            </ResponsiveContainer>
          ) : (
            <div className="h-64 flex items-center justify-center text-gray-500">
              No data available
            </div>
          )}
        </div>
      </div>

      {/* Clusters and Trends */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Top clusters */}
        <div className="bg-white rounded-lg shadow p-6">
          <h2 className="text-lg font-semibold mb-4">Top Topic Clusters</h2>
          {dashboard?.top_clusters && dashboard.top_clusters.length > 0 ? (
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={dashboard.top_clusters.slice(0, 6)} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis type="number" />
                <YAxis dataKey="name" type="category" width={120} tick={{ fontSize: 12 }} />
                <Tooltip />
                <Bar dataKey="count" fill="#3b82f6">
                  {dashboard.top_clusters.slice(0, 6).map((_, index) => (
                    <Cell key={`cell-${index}`} fill={CLUSTER_COLORS[index % CLUSTER_COLORS.length]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <div className="h-64 flex items-center justify-center text-gray-500">
              No clusters detected yet
            </div>
          )}
        </div>

        {/* Emerging trends */}
        <div className="bg-white rounded-lg shadow p-6">
          <h2 className="text-lg font-semibold mb-4">Emerging Trends</h2>
          {dashboard?.emerging_trends && dashboard.emerging_trends.length > 0 ? (
            <div className="space-y-3 max-h-72 overflow-y-auto">
              {dashboard.emerging_trends.map((trend, index) => (
                <div key={index} className="flex items-center justify-between p-3 bg-gray-50 rounded-lg">
                  <span className="font-medium text-gray-900">{trend.name}</span>
                  <span className="px-2 py-1 bg-blue-100 text-blue-800 rounded-full text-sm">
                    {trend.count} mentions
                  </span>
                </div>
              ))}
            </div>
          ) : (
            <div className="h-64 flex items-center justify-center text-gray-500">
              No trends detected yet
            </div>
          )}
        </div>
      </div>

      {/* Knowledge Gaps */}
      <div className="bg-white rounded-lg shadow p-6">
        <h2 className="text-lg font-semibold mb-4">Knowledge Gaps</h2>
        {dashboard?.knowledge_gaps && dashboard.knowledge_gaps.length > 0 ? (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {dashboard.knowledge_gaps.map((gap, index) => (
              <div key={index} className="p-4 border border-orange-200 bg-orange-50 rounded-lg">
                <div className="text-sm text-orange-800">{gap.description}</div>
                <div className="mt-2 text-xs text-orange-600">{gap.count} occurrences</div>
              </div>
            ))}
          </div>
        ) : (
          <div className="text-gray-500 text-center py-8">
            No knowledge gaps identified yet
          </div>
        )}
      </div>

      {/* Recent Jobs */}
      <div className="bg-white rounded-lg shadow p-6">
        <h2 className="text-lg font-semibold mb-4">Recent Analysis Jobs</h2>
        {jobs.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-gray-200">
              <thead className="bg-gray-50">
                <tr>
                  <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase">ID</th>
                  <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase">Status</th>
                  <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase">Model</th>
                  <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase">Progress</th>
                  <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase">Created</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-200">
                {jobs.slice(0, 5).map((job) => (
                  <tr key={job.id}>
                    <td className="px-4 py-3 text-sm text-gray-900">{job.id}</td>
                    <td className="px-4 py-3">
                      <span className={`px-2 py-1 text-xs rounded-full ${
                        job.status === 'completed' ? 'bg-green-100 text-green-800' :
                        job.status === 'running' ? 'bg-blue-100 text-blue-800' :
                        job.status === 'failed' ? 'bg-red-100 text-red-800' :
                        'bg-gray-100 text-gray-800'
                      }`}>
                        {job.status}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-sm text-gray-600">
                      {job.model_used} / {job.prompt_version}
                    </td>
                    <td className="px-4 py-3 text-sm text-gray-600">
                      {job.processed_conversations} / {job.total_conversations}
                      {job.failed_conversations > 0 && (
                        <span className="ml-2 text-red-600">({job.failed_conversations} failed)</span>
                      )}
                    </td>
                    <td className="px-4 py-3 text-sm text-gray-600">
                      {new Date(job.created_at).toLocaleString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="text-gray-500 text-center py-8">
            No analysis jobs yet
          </div>
        )}
      </div>

      {/* Analysis Configuration Modal */}
      {showAnalysisModal && (
        <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50">
          <div className="bg-white rounded-lg p-6 max-w-md w-full mx-4">
            <h2 className="text-xl font-bold mb-4">Configure Analysis</h2>

            <div className="space-y-4">
              {/* Model selection */}
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">
                  Model
                </label>
                <select
                  value={selectedModel}
                  onChange={(e) => setSelectedModel(e.target.value)}
                  className="w-full border rounded-lg px-3 py-2"
                >
                  <option value="grok">Grok (xAI)</option>
                  <option value="gemini">Gemini (Google)</option>
                  <option value="ensemble">Ensemble (Grok + Gemini)</option>
                </select>
              </div>

              {/* Prompt version selection */}
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">
                  Prompt Strategy
                </label>
                <select
                  value={selectedPrompt}
                  onChange={(e) => setSelectedPrompt(e.target.value)}
                  className="w-full border rounded-lg px-3 py-2"
                >
                  <option value="zero_shot">Zero-shot (Direct analysis)</option>
                  <option value="few_shot">Few-shot (With examples)</option>
                  <option value="chain_of_thought">Chain of Thought (Step-by-step)</option>
                </select>
              </div>

              <div className="bg-blue-50 border border-blue-200 rounded-lg p-3 text-sm text-blue-800">
                This will analyze all unanalyzed conversations with the selected model and prompt.
              </div>
            </div>

            {/* Actions */}
            <div className="flex justify-end space-x-3 mt-6">
              <button
                onClick={() => setShowAnalysisModal(false)}
                className="px-4 py-2 border border-gray-300 rounded-lg text-gray-700 hover:bg-gray-50"
              >
                Cancel
              </button>
              <button
                onClick={handleAnalyze}
                className="px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700"
              >
                Start Analysis
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
