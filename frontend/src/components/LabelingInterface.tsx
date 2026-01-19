import { useState, useEffect } from 'react'
import { evaluationApi, ConversationForLabeling } from '../api/client'

const TEST_SPLITS = [
  { id: 'normal', name: 'Normal', description: 'Standard customer support conversations', target: 50 },
  { id: 'ambiguous', name: 'Ambiguous', description: 'Sarcasm, mixed tone, irony', target: 25 },
  { id: 'time_spike', name: 'Time Spike', description: 'Simulated trending period', target: 25 },
  { id: 'hard_cases', name: 'Hard Cases', description: 'Polite anger, hidden frustration', target: 25 },
]

const CLUSTER_OPTIONS = [
  'product_issues', 'technical_support', 'billing', 'shipping',
  'account_issues', 'praise', 'complaint', 'question', 'feedback', 'other'
]

export default function LabelingInterface() {
  const [selectedSplit, setSelectedSplit] = useState('normal')
  const [currentItem, setCurrentItem] = useState<ConversationForLabeling | null>(null)
  const [loading, setLoading] = useState(false)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [stats, setStats] = useState<Record<string, { labeled: number; partial: number; target: number }>>({})

  // Form state
  const [sentiment, setSentiment] = useState<number>(0)
  const [clusters, setClusters] = useState<string[]>([])
  const [knowledgeGaps, setKnowledgeGaps] = useState<string>('')
  const [trends, setTrends] = useState<string>('')
  const [notes, setNotes] = useState<string>('')
  const [labeledBy, setLabeledBy] = useState<string>('')

  useEffect(() => {
    loadStats()
  }, [])

  useEffect(() => {
    loadNextItem()
  }, [selectedSplit])

  const loadStats = async () => {
    try {
      const res = await evaluationApi.getLabelingStats()
      setStats(res.data)
    } catch (err) {
      console.error('Failed to load stats', err)
    }
  }

  const loadNextItem = async () => {
    try {
      setLoading(true)
      setError(null)
      const res = await evaluationApi.getNextForLabeling(selectedSplit)
      setCurrentItem(res.data)

      // Pre-fill form if existing label
      if (res.data.existing_label) {
        const label = res.data.existing_label
        setSentiment(label.human_sentiment || 0)
        setClusters(label.human_clusters || [])
        setKnowledgeGaps((label.human_knowledge_gaps || []).join('\n'))
        setTrends((label.human_trends || []).join('\n'))
        setNotes(label.notes || '')
        setLabeledBy(label.labeled_by || '')
      } else {
        // Reset form
        setSentiment(0)
        setClusters([])
        setKnowledgeGaps('')
        setTrends('')
        setNotes('')
      }
    } catch (err: unknown) {
      if (err && typeof err === 'object' && 'response' in err) {
        const axiosErr = err as { response?: { status?: number } }
        if (axiosErr.response?.status === 404) {
          setError('No more conversations to label for this split')
        } else {
          setError('Failed to load conversation')
        }
      } else {
        setError('Failed to load conversation')
      }
      setCurrentItem(null)
    } finally {
      setLoading(false)
    }
  }

  const handleSubmit = async () => {
    if (!currentItem) return

    try {
      setSaving(true)
      await evaluationApi.createLabel({
        conversation_id: currentItem.conversation.id,
        human_sentiment: sentiment,
        human_clusters: clusters,
        human_knowledge_gaps: knowledgeGaps.split('\n').filter(g => g.trim()),
        human_trends: trends.split('\n').filter(t => t.trim()),
        test_split: selectedSplit,
        labeled_by: labeledBy || null,
        notes: notes || null,
      })

      await loadStats()
      await loadNextItem()
    } catch (err) {
      setError('Failed to save label')
      console.error(err)
    } finally {
      setSaving(false)
    }
  }

  const handleSkip = () => {
    loadNextItem()
  }

  const toggleCluster = (cluster: string) => {
    if (clusters.includes(cluster)) {
      setClusters(clusters.filter(c => c !== cluster))
    } else {
      setClusters([...clusters, cluster])
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex justify-between items-center">
        <h1 className="text-2xl font-bold text-gray-900">Human Labeling Interface</h1>
        <div className="flex items-center space-x-4">
          <label className="text-sm text-gray-600">Labeler:</label>
          <input
            type="text"
            value={labeledBy}
            onChange={(e) => setLabeledBy(e.target.value)}
            placeholder="Your name"
            className="border rounded px-3 py-1 text-sm"
          />
        </div>
      </div>

      {/* Test split selection and progress */}
      <div className="bg-white rounded-lg shadow p-6">
        <h2 className="text-lg font-semibold mb-4">Select Test Split</h2>
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
          {TEST_SPLITS.map((split) => {
            const splitStats = stats[split.id] || { labeled: 0, partial: 0, target: split.target }
            const progress = (splitStats.labeled / splitStats.target) * 100

            return (
              <button
                key={split.id}
                onClick={() => setSelectedSplit(split.id)}
                className={`p-4 rounded-lg border-2 text-left transition-colors ${
                  selectedSplit === split.id
                    ? 'border-blue-500 bg-blue-50'
                    : 'border-gray-200 hover:border-gray-300'
                }`}
              >
                <div className="font-medium text-gray-900">{split.name}</div>
                <div className="text-xs text-gray-500 mt-1">{split.description}</div>
                <div className="mt-3">
                  <div className="flex justify-between text-xs text-gray-600 mb-1">
                    <span>{splitStats.labeled} / {splitStats.target}</span>
                    <span>{progress.toFixed(0)}%</span>
                  </div>
                  <div className="w-full bg-gray-200 rounded-full h-2">
                    <div
                      className="bg-blue-600 h-2 rounded-full"
                      style={{ width: `${Math.min(100, progress)}%` }}
                    />
                  </div>
                </div>
              </button>
            )
          })}
        </div>
      </div>

      {/* Current conversation */}
      {loading ? (
        <div className="bg-white rounded-lg shadow p-6 flex items-center justify-center h-64">
          <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-blue-600"></div>
        </div>
      ) : error ? (
        <div className="bg-yellow-50 border border-yellow-200 rounded-lg p-6 text-yellow-700">
          {error}
        </div>
      ) : currentItem ? (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Conversation panel */}
          <div className="bg-white rounded-lg shadow p-6">
            <h2 className="text-lg font-semibold mb-4">Conversation</h2>
            <div className="space-y-4">
              <div>
                <span className="text-xs text-gray-500">Tweet ID: {currentItem.conversation.tweet_id}</span>
                <span className="ml-4 text-xs text-gray-500">
                  {currentItem.conversation.inbound ? '(Customer)' : '(Support)'}
                </span>
              </div>
              <div className="p-4 bg-gray-50 rounded-lg">
                <p className="text-gray-900">{currentItem.conversation.text}</p>
              </div>
              <div className="text-xs text-gray-500">
                {new Date(currentItem.conversation.created_at).toLocaleString()}
              </div>

              {/* AI Insight preview */}
              {currentItem.latest_insight && (
                <div className="mt-6 p-4 border border-blue-200 bg-blue-50 rounded-lg">
                  <div className="text-sm font-medium text-blue-800 mb-2">AI Insight (for reference)</div>
                  <div className="text-sm text-blue-700 space-y-1">
                    <div>Sentiment: {currentItem.latest_insight.sentiment_score?.toFixed(2)}</div>
                    <div>Clusters: {currentItem.latest_insight.clusters?.join(', ') || 'None'}</div>
                    <div>Gaps: {currentItem.latest_insight.knowledge_gaps?.join(', ') || 'None'}</div>
                    <div className="text-xs mt-2 text-blue-600">
                      {currentItem.latest_insight.reasoning}
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Labeling form */}
          <div className="bg-white rounded-lg shadow p-6">
            <h2 className="text-lg font-semibold mb-4">Your Labels</h2>

            {/* Sentiment slider */}
            <div className="mb-6">
              <label className="block text-sm font-medium text-gray-700 mb-2">
                Sentiment Score: {sentiment.toFixed(2)}
              </label>
              <input
                type="range"
                min="-1"
                max="1"
                step="0.1"
                value={sentiment}
                onChange={(e) => setSentiment(parseFloat(e.target.value))}
                className="w-full h-2 bg-gray-200 rounded-lg appearance-none cursor-pointer"
              />
              <div className="flex justify-between text-xs text-gray-500 mt-1">
                <span>Negative (-1)</span>
                <span>Neutral (0)</span>
                <span>Positive (1)</span>
              </div>
            </div>

            {/* Clusters */}
            <div className="mb-6">
              <label className="block text-sm font-medium text-gray-700 mb-2">
                Topic Clusters (select all that apply)
              </label>
              <div className="flex flex-wrap gap-2">
                {CLUSTER_OPTIONS.map((cluster) => (
                  <button
                    key={cluster}
                    onClick={() => toggleCluster(cluster)}
                    className={`px-3 py-1 rounded-full text-sm transition-colors ${
                      clusters.includes(cluster)
                        ? 'bg-blue-600 text-white'
                        : 'bg-gray-100 text-gray-700 hover:bg-gray-200'
                    }`}
                  >
                    {cluster}
                  </button>
                ))}
              </div>
            </div>

            {/* Knowledge gaps */}
            <div className="mb-6">
              <label className="block text-sm font-medium text-gray-700 mb-2">
                Knowledge Gaps (one per line)
              </label>
              <textarea
                value={knowledgeGaps}
                onChange={(e) => setKnowledgeGaps(e.target.value)}
                placeholder="e.g., Unresolved refund request"
                className="w-full border rounded-lg p-3 text-sm"
                rows={3}
              />
            </div>

            {/* Trends */}
            <div className="mb-6">
              <label className="block text-sm font-medium text-gray-700 mb-2">
                Trends (one per line)
              </label>
              <textarea
                value={trends}
                onChange={(e) => setTrends(e.target.value)}
                placeholder="e.g., #iOSupdate complaints"
                className="w-full border rounded-lg p-3 text-sm"
                rows={2}
              />
            </div>

            {/* Notes */}
            <div className="mb-6">
              <label className="block text-sm font-medium text-gray-700 mb-2">
                Notes (optional)
              </label>
              <textarea
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Any additional observations..."
                className="w-full border rounded-lg p-3 text-sm"
                rows={2}
              />
            </div>

            {/* Actions */}
            <div className="flex justify-between">
              <button
                onClick={handleSkip}
                className="px-4 py-2 border border-gray-300 rounded-lg text-gray-700 hover:bg-gray-50"
              >
                Skip
              </button>
              <button
                onClick={handleSubmit}
                disabled={saving}
                className="px-6 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50"
              >
                {saving ? 'Saving...' : 'Save & Next'}
              </button>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  )
}
